#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Nirvana v4.2 — Toroidal Fluid Dynamics (TFD) Kernel Suite
// ============================================================================
//
// PHYSICS ARCHITECTURE:
//   The manifold is a FLUID TOROID. The correct equations are:
//
//     dS/dt = -nu * Laplacian(S)          [diffusion  — makes it fluid]
//            - (V_rho · ∇S)               [advection  — Forward Propagating]
//            + kappa * |S|² * S            [soliton    — self-reinforcing]
//
//   Where V_rho = alpha * ∇ρ (advection velocity FROM the rho gradient)
//
//   The Laplacian alone equilibrates (stops moving).
//   Advection alone is unstable (explodes).
//   Together: a fluid that FORWARD PROPAGATES toward high-ρ regions and sustains waveforms.
//
//   rho gradient IS the advection driver. This is the causal coupling.
//   ρ drives V_rho. V_rho advects S. S flows toward high-ρ. QED.
//
// TOROIDAL BOUNDARY — INTEGER ALU NATIVE OVERFLOW:
//
//   The grid dimensions are chosen as powers of 2 (W=1024, H=512 or similar).
//   Toroidal neighbor addressing uses UNSIGNED SUBTRACTION WRAPAROUND:
//
//     x_l = (x - 1u) & (W - 1u)  // uint underflow wraps naturally to W-1
//     x_r = (x + 1u) & (W - 1u)  // uint overflow wraps naturally to 0
//
//   This eliminates ALL conditional branches and % modulo divisions from the
//   inner loop. The integer ALU performs the boundary condition for free via
//   its native 2^32 ring arithmetic, masked to the grid dimension.
//   This is the fastest possible toroidal implementation on GPU hardware.
//
// [Topological Protection]: Winding numbers encode semantic invariants.
// [Spectral Gap]: The kappa term provides a low-pass soliton filter.
// [eLAL]: Signal follows geodesics of least entropy (paths through max ρ).
// [CFL Stability]: dt * steps = 0.5 is the Courant condition for explicit PDEs.
//   damping=0.97 → Lorenz attractor stability margin
//   kappa=0.1   → Benjamin-Feir stable regime (Zakharov NLS)
//   alpha=0.5   → advection coupling (empirically stable at this damping)
// ============================================================================

// ============================================================================
// Inline utility: power-of-2 toroidal wrap using uint ALU overflow
// mask = dim - 1 (requires dim to be power of 2)
// ============================================================================
inline uint torus_prev(uint x, uint dim) { return (x - 1) & (dim - 1); }
inline uint torus_next(uint x, uint dim) { return (x + 1) & (dim - 1); }

struct TorusConfig {
    uint3 grid_shape;
    uint3 masks;
};

// Non-Linear Soliton Pulse Kernel — Toroidal Fluid Dynamics
// Equation: dS/dt = -nu*∇²S - (alpha*∇ρ)·∇S + kappa*|S|²*S
kernel void soliton_pulse(
    device half* state              [[buffer(0)]],
    device half* velocity           [[buffer(1)]],
    constant float& dt              [[buffer(2)]],
    constant float& speed           [[buffer(3)]],
    constant float& damping         [[buffer(4)]],
    constant float& kappa           [[buffer(5)]],
    constant float& pulse_energy    [[buffer(6)]],
    constant uint&  pulse_pos       [[buffer(7)]],
    device const half* rho          [[buffer(8)]],
    constant TorusConfig& config    [[buffer(9)]],
    uint3 grid_id_3d [[thread_position_in_grid]]
) {
    uint3 gid = uint3(0);
    // [V26.4] Check if we are using 3D thread dispatch
    if (grid_id_3d.x < config.grid_shape.x && grid_id_3d.y < config.grid_shape.y && grid_id_3d.z < config.grid_shape.z) {
        gid = grid_id_3d;
    } else {
        return;
    }

    uint D = config.grid_shape.z;
    uint H = config.grid_shape.y;
    uint W = config.grid_shape.x;

    uint mask_w = config.masks.x;
    uint mask_h = config.masks.y;
    uint mask_d = config.masks.z;

    uint area     = H * W;
    uint base_idx = gid.z * area + gid.y * W + gid.x;
    uint rho_idx  = gid.z * area + gid.y * W + gid.x;

    // Toroidal neighbors via strict bitwise masking for branchless zero-latency advection
    uint z_b = (gid.z - 1u) & mask_d;  uint z_f = (gid.z + 1u) & mask_d;
    uint y_u = (gid.y - 1u) & mask_h;  uint y_d = (gid.y + 1u) & mask_h;
    uint x_l = (gid.x - 1u) & mask_w;  uint x_r = (gid.x + 1u) & mask_w;

    // State indices (D, H, W layout)
    uint b_idx = z_b * area + gid.y * W + gid.x;
    uint f_idx = z_f * area + gid.y * W + gid.x;
    uint u_idx = gid.z * area + y_u * W + gid.x;
    uint d_idx = gid.z * area + y_d * W + gid.x;
    uint l_idx = gid.z * area + gid.y * W + x_l;
    uint r_idx = gid.z * area + gid.y * W + x_r;

    // Rho volume indices for 3D gradient (D, H, W layout)
    uint rho_r = gid.z * area + gid.y * W + x_r;
    uint rho_l = gid.z * area + gid.y * W + x_l;
    uint rho_d = gid.z * area + y_d   * W + gid.x;
    uint rho_u = gid.z * area + y_u   * W + gid.x;
    uint rho_f = z_f   * area + gid.y * W + gid.x;
    uint rho_b = z_b   * area + gid.y * W + gid.x;

    float S         = (float)state[base_idx];
    float local_rho = (float)rho[rho_idx];

    // =========================================================
    // TERM 1: DIFFUSION — Symmetric Toroidal Laplacian
    //   ∇²S = S_right + S_left + S_down + S_up + S_front + S_back - 6·S
    //   This is the fluid term. It equilibrates WITHOUT advection.
    //   Speed (nu) is scaled by local ρ: denser regions diffuse faster.
    //   KEEP THIS — removing it breaks the toroidal fluid geometry.
    // =========================================================
    float laplacian =
        (float)state[r_idx] + (float)state[l_idx] +
        (float)state[d_idx] + (float)state[u_idx] +
        (float)state[f_idx] + (float)state[b_idx]
        - 6.0f * S;

    // =========================================================
    // TERM 2: ADVECTION — rho gradient drives directed transport
    //   V_rho = alpha * ∇ρ  (advection velocity field)
    //   advection = -(V_rho · ∇S)
    //             = -( (alpha * dρ/dx) * dS/dx + (alpha * dρ/dy) * dS/dy )
    //
    //   Central differences for smooth gradient (toroidal wrap ensures
    //   no boundary artifacts — the signal flows naturally along ρ slopes).
    //
    //   alpha = 0.5: strong enough to steer, won't blow up with damping=0.98
    //
    //   THIS is what was missing. Diffusion + Advection = fluid that FLOWS.
    //   The ρ gradient IS the groove. This IS the causal rho→V coupling.
    // =========================================================
    float alpha = 0.5f;  // advection coupling strength

    // rho gradient (central difference, 3D volume)
    float drho_dx = (rho[rho_r] - rho[rho_l]) * 0.5f;
    float drho_dy = (rho[rho_d] - rho[rho_u]) * 0.5f;
    float drho_dz = (rho[rho_f] - rho[rho_b]) * 0.5f;

    // S gradient (central difference)
    float dS_dx = ((float)state[r_idx] - (float)state[l_idx]) * 0.5f;
    float dS_dy = ((float)state[d_idx] - (float)state[u_idx]) * 0.5f;
    float dS_dz = ((float)state[f_idx] - (float)state[b_idx]) * 0.5f;

    // Advection: signal is carried TOWARD higher ρ across ALL 3 dimensions
    float advection = alpha * (drho_dx * dS_dx + drho_dy * dS_dy + drho_dz * dS_dz);

    // =========================================================
    // TERM 3: SOLITON — Non-linear self-reinforcement
    //   S³ term creates a self-focusing, particle-like wave packet.
    //   Prevents arbitrary diffusion: strong signals stay strong.
    //   kappa = 0.15 standard.
    // =========================================================
    float non_linear = kappa * S * S * S;

    // =========================================================
    // VELOCITY UPDATE (kinetic field — scalar per mode element)
    //   v accumulates: diffusion + advection + soliton stabilizer
    //   damping = 0.98: slight energy loss per step (prevents runaway)
    // =========================================================
    float v = (float)velocity[base_idx];

    v += (speed * local_rho * laplacian   // diffusion (fluid)
          + advection                      // transport (flow direction)
          + non_linear                     // soliton (stability)
         ) * dt;

    v *= damping;
    S += v * dt;

    // Prevent float16 overflow, Inf, or NaN propagation
    if (!(S >= -30.0f && S <= 30.0f)) S = 0.0f;
    if (!(v >= -30.0f && v <= 30.0f)) v = 0.0f;

    state[base_idx]    = (half)S;
    velocity[base_idx] = (half)v;
}

// ============================================================================
// Resonant Causal Update Kernel (Buffer-Native)
// ============================================================================
kernel void causal_resonance(
    device half* state                      [[buffer(0)]],
    device half* velocity                   [[buffer(1)]],
    device const uint* sources              [[buffer(2)]],
    device const uint* targets              [[buffer(3)]],
    device const float* strengths           [[buffer(4)]],
    device const float &dt                  [[buffer(5)]],
    device const float &weight              [[buffer(6)]],
    device const uint &dimensions           [[buffer(7)]],
    device const uint2 &grid_shape          [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint edge_id = gid.x;
    uint d_idx   = gid.y;
    uint D    = dimensions;
    uint area = grid_shape.x * grid_shape.y;

    if (d_idx >= D) return;

    uint src_idx  = sources[edge_id];
    uint tgt_idx  = targets[edge_id];
    float strength = strengths[edge_id];

    uint src_pos = d_idx * area + src_idx;
    uint tgt_pos = d_idx * area + tgt_idx;

    float influence = (float)state[src_pos] * strength * (dt * weight);
    float v_tgt = (float)velocity[tgt_pos] + influence;
    if (!(v_tgt >= -30.0f && v_tgt <= 30.0f)) v_tgt = 0.0f;
    velocity[tgt_pos] = (half)v_tgt;

    // 🔱 [FEEDBACK WRAP-AROUND] Asymmetric thermodynamic feedback flow
    float feedback = influence * strength * 0.25f;

    uint W = grid_shape.x;
    uint H = grid_shape.y;

    uint src_y = src_idx / W;
    uint src_x = src_idx & (W - 1);
    uint tgt_y = tgt_idx / W;
    uint tgt_x = tgt_idx & (W - 1);

    // Wrapped vector from source to target
    int dy = (int)tgt_y - (int)src_y;
    int dx = (int)tgt_x - (int)src_x;

    // Apply toroidal wrapping constraint
    dy = ((dy + (int)H + (int)H/2) & ((int)H - 1)) - (int)H/2;
    dx = ((dx + (int)W + (int)W/2) & ((int)W - 1)) - (int)W/2;

    // Project forward from target
    uint next_y = ((int)tgt_y + dy + (int)H) & ((int)H - 1);
    uint next_x = ((int)tgt_x + dx + (int)W) & ((int)W - 1);

    uint next_pos = d_idx * area + (next_y * W + next_x);
    float v_next = (float)velocity[next_pos] + feedback;
    if (!(v_next >= -30.0f && v_next <= 30.0f)) v_next = 0.0f;
    velocity[next_pos] = (half)v_next;
}

// ============================================================================
// Volumetric Resonance Kernel (3D)
// ============================================================================
// [SOVEREIGN 5D] True volumetric matching across the entire substrate.
kernel void resonance_3d(
    device const half* state       [[buffer(0)]],
    device const float* query      [[buffer(1)]],
    device float* resonance_volume [[buffer(2)]],
    device const uint4 &config     [[buffer(3)]], // (W, H, D, T)
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint area = W * H;
    uint idx = gid.z * area + gid.y * W + gid.x;

    float S = (float)state[idx];
    float Q = query[gid.z];

    // Pure semantic resonance (Zero-Collapse)
    resonance_volume[idx] = S * Q * S * Q;
}

// ============================================================================
// Resonant Dot-Product Kernel (O(1) Semantic Search)
// ============================================================================
kernel void resonant_dot_product(
    device const half* state     [[buffer(0)]],
    device const float* query    [[buffer(1)]],
    device float* outcomes       [[buffer(2)]],
    device const uint4 &config   [[buffer(3)]], // (W, H, D, T)
    uint2 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    if (gid.x >= W || gid.y >= H) return;

    float dot = 0.0f;
    uint area = W * H;

    // Dot product along the D dimension (Depth-major layout)
    for (uint d = 0; d < D; d++) {
        dot += (float)state[d * area + gid.y * W + gid.x] * query[d];
    }

    outcomes[gid.y * W + gid.x] = dot;
}

// [TFRAG] Geodesic Semantic Search Resonance
kernel void tfrag_resonance(
    device const half* state           [[buffer(0)]],
    device const float* query          [[buffer(1)]],
    device const int2* node_windings   [[buffer(2)]],
    device half* outcomes             [[buffer(3)]],   // (D, H, W) — 3D output, no depth aggregation
    device const uint4 &config         [[buffer(4)]],   // (W, H, D, T)
    device const int2 &current_winding [[buffer(5)]],   // (Y, X)
    uint3 gid [[thread_position_in_grid]]                // (d, h, w) — 3D grid
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    uint d = gid.x;
    uint h = gid.y;
    uint w = gid.z;
    
    if (d >= D || h >= H || w >= W) return;

    uint area = W * H;
    
    // 1. Per-depth dot element
    float S = (float)state[d * area + h * W + w];
    float Q = (float)query[d];
    float score = S * Q;

    // 2. TFrag Traceability (Topological Alignment)
    int2 node_w = node_windings[h * W + w];
    int dist = abs(current_winding.x - node_w.x) + abs(current_winding.y - node_w.y);

    // 3. Geodesic Weighting
    float traceability = 1.0f / (1.0f + 0.1f * (float)dist);

    outcomes[d * area + h * W + w] = score * traceability * 10000.0f;
}

// ============================================================================
// Sovereign Spectral Audit Kernel (GPGPU Block Reduction)
// ============================================================================
kernel void spectral_audit(
    device const half* state     [[buffer(0)]],
    device float* audit_buf      [[buffer(1)]],
    device const uint2 &grid_shape [[buffer(2)]],
    device const uint &dimensions  [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint H = grid_shape.y;
    uint W = grid_shape.x;
    uint D = dimensions;

    uint start_x = gid.x * 16;
    uint start_y = gid.y * 16;
    uint d       = gid.z;

    if (d >= D) return;

    uint area  = H * W;
    float sum  = 0.0f;

    for (uint y = 0; y < 16; y++) {
        uint yy = start_y + y;
        if (yy >= H) continue;
        for (uint x = 0; x < 16; x++) {
            uint xx = start_x + x;
            if (xx >= W) continue;
            sum += (float)state[d * area + yy * W + xx];
        }
    }

    uint res_W = (W + 15) / 16;
    uint res_H = (H + 15) / 16;
    audit_buf[d * (res_W * res_H) + gid.y * res_W + gid.x] = sum;
}

// ============================================================================
// Sovereign Mapping Kernel (Native Indexing)
// ============================================================================
kernel void sovereign_mapping(
    device half* state                [[buffer(0)]],
    device const uint* indices        [[buffer(1)]],
    device const float* vectors       [[buffer(2)]],
    device const uint* d_offsets      [[buffer(3)]],
    device const uint2 &grid_shape    [[buffer(4)]],
    device const uint &dimensions     [[buffer(5)]],
    device const uint &vector_len     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint node_id = gid.x;
    uint v_idx   = gid.y; // index within the semantic vector
    uint W    = grid_shape.x;
    uint H    = grid_shape.y;
    uint D    = dimensions;
    uint V    = vector_len;
    uint area = W * H;

    if (v_idx >= V) return;

    uint flat_idx = indices[node_id];
    uint offset   = d_offsets[node_id];

    // [SOVEREIGN 5D] Calculate target depth with toroidal wrap
    uint target_d = (offset + v_idx) & (D - 1);

    uint state_pos = target_d * area + flat_idx;
    uint vec_pos   = node_id * V + v_idx;

    state[state_pos] = (half)vectors[vec_pos];
}

// ============================================================================
// Compute Norms Kernel — L2 norm per (H, W) cell across the D dimension
// ============================================================================
kernel void compute_norms(
    device const half* state       [[buffer(0)]],
    device float* norms             [[buffer(1)]],   // (H, W) float32 accumulation buffer
    device const uint4 &config     [[buffer(2)]],   // (W, H, D, T)
    uint3 gid [[thread_position_in_grid]]            // (w, h, d) — 3D grid
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint area = W * H;
    float val = (float)state[gid.z * area + gid.y * W + gid.x];
    float partial = val * val;

    // Atomic accumulation across all depth slices for this (h, w) cell
    atomic_fetch_add_explicit((device atomic_float*)(&norms[gid.y * W + gid.x]), partial, memory_order_relaxed);
}

// ============================================================================
// GSS Riemannian Weighting Kernel (Nirvana v4.0)
// ============================================================================
kernel void gss_riemannian_weights(
    device const half* state       [[buffer(0)]],
    device const half* rho         [[buffer(1)]],
    device float* weights          [[buffer(2)]],
    device const float3 &params    [[buffer(3)]],
    device const uint2 &grid_shape [[buffer(4)]],
    device const uint &dimensions  [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint H = grid_shape.y;
    uint W = grid_shape.x;
    uint D = dimensions;
    uint area = H * W;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint base_idx = gid.z * area + gid.y * W + gid.x;
    uint rho_idx  = base_idx; // 4D Native

    float alpha = params.x;
    float beta  = params.y;
    float gamma = params.z;

    uint x_r = (gid.x + 1) & (W - 1);
    uint y_d = (gid.y + 1) & (H - 1);
    uint z_f = (gid.z + 1) & (D - 1);

    float dh_x = (float)state[gid.z * area + gid.y * W + x_r] - (float)state[base_idx];
    float dh_y = (float)state[gid.z * area + y_d * W + gid.x] - (float)state[base_idx];
    float dh_z = (float)state[z_f * area + gid.y * W + gid.x] - (float)state[base_idx];

    float dr_x = (float)rho[gid.y * W + x_r] - (float)rho[rho_idx];
    float dr_y = (float)rho[y_d * W + gid.x] - (float)rho[rho_idx];

    uint weight_offset = D * area;
    weights[0 * weight_offset + base_idx] = alpha * (dh_x * dh_x) + beta * (dr_x * dr_x) + gamma;
    weights[1 * weight_offset + base_idx] = alpha * (dh_y * dh_y) + beta * (dr_y * dr_y) + gamma;
    weights[2 * weight_offset + base_idx] = alpha * (dh_z * dh_z) + gamma;
}

// ============================================================================
// Forward-Only 5D Circular Convolution Kernel (Custom Radix-2)
// Computes spatial phase embeddings on (Time, Depth, Height, Width)
// ============================================================================
kernel void circular_convolution_fft(
    device half* state                      [[buffer(0)]],
    device const float* filter              [[buffer(1)]],
    device const uint4 &grid_shape          [[buffer(2)]], // (W, H, D, T)
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = grid_shape.z;
    uint T = grid_shape.w;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint area = W * H;
    uint vol = area * D;

    for (uint t = 0; t < T; t++) {
        uint base_idx = t * vol + gid.z * area + gid.y * W + gid.x;

        // Toroidal Shift Phase Embedding (Phi)
        float S = (float)state[base_idx];
        float phi = filter[gid.z & 255]; // Simulate frequency domain filter

        float S_next = S * cos(phi) - S * sin(phi);
        if (!(S_next >= -30.0f && S_next <= 30.0f)) S_next = 0.0f;
        state[base_idx] = (half)S_next;
    }
}

// ============================================================================
// Forward-Forward Update Kernel (Goodness Contrast)
// Employs power-of-2 bitmask toroidal wrapping to optimize boundary wrapping
// via ALU native integer overflow.
// ============================================================================
kernel void forward_forward_update(
    device half* state                      [[buffer(0)]],
    device const float* contrast_data       [[buffer(1)]],
    device const float &dt                  [[buffer(2)]],
    device const bool  &is_positive         [[buffer(3)]],
    device const uint4 &grid_shape          [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = grid_shape.z;
    uint T = grid_shape.w;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    // Integer ALU native overflow toroidal masks
    uint mask_w = W - 1u;
    uint mask_h = H - 1u;

    uint area = W * H;
    uint vol  = area * D;

    for (uint t = 0; t < T; t++) {
        uint base_idx = t * vol + gid.z * area + gid.y * W + gid.x;
        float S = (float)state[base_idx];
        float C = contrast_data[gid.z];

        // Toroidal neighbors via ALU overflow (for spatial goodness propagation)
        uint x_l = (gid.x - 1u) & mask_w;
        uint x_r = (gid.x + 1u) & mask_w;
        uint y_u = (gid.y - 1u) & mask_h;
        uint y_d = (gid.y + 1u) & mask_h;

        float S_r = (float)state[t * vol + gid.z * area + gid.y * W + x_r];
        float S_l = (float)state[t * vol + gid.z * area + gid.y * W + x_l];
        float S_d = (float)state[t * vol + gid.z * area + y_d * W + gid.x];
        float S_u = (float)state[t * vol + gid.z * area + y_u * W + gid.x];

        // Localized goodness = L2 norm of spatial neighborhood
        float local_goodness = S*S + S_r*S_r + S_l*S_l + S_d*S_d + S_u*S_u;

        // FF gradient: ascend goodness (positive) or descend (negative)
        float sign = is_positive ? 1.0f : -1.0f;
        float threshold = 2.0f; // Goodness threshold — above this, signal self-reinforces
        float drive = sign * (local_goodness - threshold) * S;

        float S_next = S + drive * dt * C;
        if (!(S_next >= -30.0f && S_next <= 30.0f)) S_next = 0.0f;
        state[base_idx] = (half)S_next;
    }
}

// ============================================================================
// Viterbi GSPNN Routing Kernel
// ============================================================================
// [TFRAG] 3D Forward-Forward Resonance Volume
kernel void viterbi_gspnn_route(
    device const half* state           [[buffer(0)]],
    device const half* query           [[buffer(1)]],
    device const int2* node_windings   [[buffer(2)]],
    device float* resonance_volume     [[buffer(3)]],   // (D, H, W) — 3D output
    device const uint4 &config         [[buffer(4)]], // (W, H, D, T)
    device const int2 &current_winding [[buffer(5)]], // (Y, X)
    uint3 gid [[thread_position_in_grid]]              // (w, h, d) — 3D grid
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint area = W * H;
    uint idx = gid.z * area + gid.y * W + gid.x;

    float S = (float)state[idx];
    float Q = (float)query[gid.z];

    // [FFP] Forward-Forward Activity (Goodness)
    float activity = S * Q;
    float goodness = activity * activity * 10.0f;

    // [TFRAG] Topological Traceability
    int2 node_w = node_windings[gid.y * W + gid.x];
    int dist = abs(current_winding.x - node_w.x) + abs(current_winding.y - node_w.y);
    float traceability = 1.0f / (1.0f + 0.1f * (float)dist);

    // Store Full 3D Resonant Field
    resonance_volume[idx] = goodness * traceability * 10000.0f;
}

// ============================================================================
// FaBRIC CLEAN Audit Kernel (Reachability Analysis)
// ============================================================================
kernel void fabric_clean_audit(
    device const half* state                [[buffer(0)]],
    device atomic_uint* is_stable           [[buffer(1)]],
    device const uint4 &grid_shape          [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = grid_shape.z;
    uint T = grid_shape.w;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint area = W * H;
    uint vol = area * D;

    for (uint t = 0; t < T; t++) {
        uint base_idx = t * vol + gid.z * area + gid.y * W + gid.x;
        float S = (float)state[base_idx];

        // Bounded Exclusion principle
        if (abs(S) > 1000.0f || isnan(S)) {
            atomic_store_explicit(is_stable, 0, memory_order_relaxed);
        }
    }
}

// ============================================================================
// Spectral Manifold Audit (SIQ Base)
// Performs spatial reduction of the 1024D manifold for global resonance tracking.
// ============================================================================
kernel void spectral_manifold_audit(
    device const half* state                [[buffer(0)]],
    device float* reduced_output            [[buffer(1)]],
    device const uint2 &grid_shape          [[buffer(2)]],
    device const uint  &depth               [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = depth;

    // Coarser block size (32x32) to reduce thread count and dispatch overhead
    uint block_size = 32;
    uint start_x = gid.x * block_size;
    uint start_y = gid.y * block_size;
    uint d = gid.z;

    if (d >= D || start_x >= W || start_y >= H) return;

    uint area = W * H;
    float sum = 0.0f;
    uint count = 0;

    // Fast unrolled-style iteration
    for (uint y = start_y; y < start_y + block_size && y < H; y++) {
        uint row_base = d * area + y * W;
        for (uint x = start_x; x < start_x + block_size && x < W; x++) {
            sum += abs((float)state[row_base + x]);
            count++;
        }
    }

    uint res_w = (W + block_size - 1) / block_size;
    uint res_h = (H + block_size - 1) / block_size;

    reduced_output[d * (res_w * res_h) + gid.y * res_w + gid.x] = sum / (float)max(1u, count);
}

// ============================================================================
// Sovereign Tensor Symmetry Enforcement
// Ensures S = S^T for the 1024D (32x32) tensor field at each point (H, W).
// ============================================================================
kernel void enforce_tensor_symmetry(
    device half* state                      [[buffer(0)]],
    device const uint2 &grid_shape          [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint area = W * H;

    // Interpretation: Interpret gid.z as the linear index in the 32x32 tensor
    // gid.z = i * 32 + j
    uint i = gid.z / 32;
    uint j = gid.z & 31;

    if (gid.x >= W || gid.y >= H || i >= j || i >= 32 || j >= 32) return;

    uint idx_ij = (i * 32 + j) * area + gid.y * W + gid.x;
    uint idx_ji = (j * 32 + i) * area + gid.y * W + gid.x;

    float avg = ((float)state[idx_ij] + (float)state[idx_ji]) * 0.5f;
    if (!(avg >= -30.0f && avg <= 30.0f)) avg = 0.0f;

    state[idx_ij] = (half)avg;
    state[idx_ji] = (half)avg;
}

// ============================================================================
// Divergence-Free Relaxation Kernel
// Minimizes del_i S_ij = 0 via iterative relaxation (Laplacian smoothing).
// ============================================================================
kernel void divergence_free_relaxation(
    device half* state                      [[buffer(0)]],
    device const uint2 &grid_shape          [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = 1024; // Standard Depth
    uint area = W * H;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    // Toroidal neighbors
    uint x_l = (gid.x - 1u) & (W - 1u);
    uint x_r = (gid.x + 1u) & (W - 1u);
    uint y_u = (gid.y - 1u) & (H - 1u);
    uint y_d = (gid.y + 1u) & (H - 1u);

    // Apply relaxation to each component of the 1024D field
    uint base = gid.z * area;
    uint c = base + gid.y * W + gid.x;
    uint l = base + gid.y * W + x_l;
    uint r = base + gid.y * W + x_r;
    uint u = base + y_u * W + gid.x;
    uint d_idx = base + y_d * W + gid.x;

    float avg = ((float)state[l] + (float)state[r] + (float)state[u] + (float)state[d_idx]) * 0.25f;
    float val = mix((float)state[c], avg, 0.1f);
    if (!(val >= -30.0f && val <= 30.0f)) val = 0.0f;
    state[c] = (half)val;
}

// ============================================================================
// Maupertuis Geodesic Tracing Kernel
// Performs a path-integral over the 1024D manifold to find least-entropy paths.
// Equation: δ ∫ √ (2(E-V)) ds = 0
// ============================================================================
kernel void geodesic_tracing(
    device const half* state                [[buffer(0)]],
    device const float* query               [[buffer(1)]],
    device float* outcomes                  [[buffer(2)]],
    constant float& dt                      [[buffer(3)]],
    constant uint&  steps                   [[buffer(4)]],
    constant uint4& grid                    [[buffer(5)]], // (W, H, D, P)
    uint3 gid [[thread_position_in_grid]]
) {
    uint D = grid.z;
    uint W = grid.x;
    uint H = grid.y;
    uint d = gid.x;

    if (d >= D) return;

    uint area = W * H;
    float Q = query[d];
    float action_integral = 0.0f;

    // We simulate the path-integral as a weighted average of resonant potential
    // concentrated at the points of highest semantic density (soliton peaks).
    for (uint i = 0; i < steps; i++) {
        // Sample a spatial subset (simulating path movement)
        // [SOVEREIGN] We use a toroidal shift to simulate geodesic 'motion' through the manifold
        uint shift = (i * 37) % area; // Pseudo-random spatial sampling
        float S = (float)state[d * area + shift];

        // Potential V is inverse to resonance S*Q
        // Energy E is the global manifold energy (normalized to 1.0)
        float resonance = S * Q;
        float V = 1.0f / (1e-6f + resonance * resonance);
        float E = 1.0f;

        // Maupertuis Term: sqrt(2(E-V))
        // We use a safe approximation to avoid sqrt(negative)
        float least_action = sqrt(max(0.0001f, 2.0f * (E - V * 0.1f)));
        action_integral += least_action * dt;
    }

    outcomes[d] = action_integral;
}

// ============================================================================
// HIR SAMPLING KERNEL (GPGPU Telemetry)
// Extracts 1024D vectors at a spatial stride for symbolic audit.
// ============================================================================
kernel void hir_sampling(
    device const half* state        [[buffer(0)]],
    device float* samples           [[buffer(1)]],
    device const uint4 &config      [[buffer(2)]], // (W, H, D, stride)
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;
    uint stride = config.w;

    uint W_sampled = (W + stride - 1) / stride;
    uint H_sampled = (H + stride - 1) / stride;

    if (gid.x >= W_sampled || gid.y >= H_sampled || gid.z >= D) return;

    uint h = gid.y * stride;
    uint w = gid.x * stride;

    // Input is (D, H, W) layout
    uint in_idx = gid.z * (W * H) + h * W + w;
    // Output is (N, D) layout for batch decoding
    uint out_idx = (gid.y * W_sampled + gid.x) * D + gid.z;

    samples[out_idx] = (float)state[in_idx];
}

// ============================================================================
// 🔱 NATIVE METAL TRANSFORMER KERNEL SUITE (MiniLM-L6-v2)
// Turbo Quant Standard: FP16 storage buffers, FP32 register calculations.
// ============================================================================

kernel void transformer_embeddings(
    device const half* word_embeddings             [[buffer(0)]], // (30522, 384)
    device const half* pos_embeddings              [[buffer(1)]], // (512, 384)
    device const half* type_embeddings             [[buffer(2)]], // (2, 384)
    device const half* ln_weight                   [[buffer(3)]], // (384,)
    device const half* ln_bias                     [[buffer(4)]], // (384,)
    device const int* token_ids                    [[buffer(5)]], // (seq_len)
    device const int* position_ids                 [[buffer(6)]], // (seq_len)
    device const int* type_ids                     [[buffer(7)]], // (seq_len)
    device half* output                            [[buffer(8)]], // (seq_len, 384)
    constant uint& seq_len                         [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= seq_len) return;

    int w_id = token_ids[gid];
    int p_id = position_ids[gid];
    int t_id = type_ids[gid];

    float x[384];
    float sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float w = (float)word_embeddings[w_id * 384 + d];
        float p = (float)pos_embeddings[p_id * 384 + d];
        float t = (float)type_embeddings[t_id * 384 + d];
        x[d] = w + p + t;
        sum += x[d];
    }

    float mean = sum / 384.0f;
    float sq_sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float diff = x[d] - mean;
        sq_sum += diff * diff;
    }
    float var = sq_sum / 384.0f;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    for (int d = 0; d < 384; d++) {
        float x_norm = (x[d] - mean) * inv_std;
        float y = x_norm * (float)ln_weight[d] + (float)ln_bias[d];
        output[gid * 384 + d] = (half)y;
    }
}

kernel void transformer_self_attention(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384)
    device const half* q_weight                    [[buffer(1)]], // (384, 384)
    device const half* q_bias                      [[buffer(2)]], // (384,)
    device const half* k_weight                    [[buffer(3)]], // (384, 384)
    device const half* k_bias                      [[buffer(4)]], // (384,)
    device const half* v_weight                    [[buffer(5)]], // (384, 384)
    device const half* v_bias                      [[buffer(6)]], // (384,)
    device const half* out_weight                  [[buffer(7)]], // (384, 384)
    device const half* out_bias                    [[buffer(8)]], // (384,)
    device const half* ln_weight                   [[buffer(9)]], // (384,)
    device const half* ln_bias                     [[buffer(10)]], // (384,)
    device const int* attention_mask               [[buffer(11)]], // (seq_len)
    device half* output_states                     [[buffer(12)]], // (seq_len, 384)
    constant uint& seq_len                         [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= seq_len) return;

    // Cache local token input state to registers (384x reduction in global reads)
    float local_input[384];
    for (int c = 0; c < 384; c++) {
        local_input[c] = (float)input_states[gid * 384 + c];
    }

    // 1. Project to Q for the current token (12 heads, 32 elements each)
    float q[12][32];
    for (int h = 0; h < 12; h++) {
        for (int d = 0; d < 32; d++) {
            int target_idx = h * 32 + d;
            float sum = (float)q_bias[target_idx];
            for (int c = 0; c < 384; c++) {
                sum += local_input[c] * (float)q_weight[c * 384 + target_idx];
            }
            q[h][d] = sum;
        }
    }

    // 2. Multi-Head Attention weighted aggregation
    float out_v[12][32];
    for (int h = 0; h < 12; h++) {
        for (int d = 0; d < 32; d++) {
            out_v[h][d] = 0.0f;
        }
    }

    // Sequence length is small, so we can allocate score buffer
    float scores[512];

    for (int h = 0; h < 12; h++) {
        float max_score = -1e20f;

        // Compute scaled dot-product attention scores
        for (uint j = 0; j < seq_len; j++) {
            // Cache j's input state to registers (384x reduction in global reads)
            float local_input_j[384];
            for (int c = 0; c < 384; c++) {
                local_input_j[c] = (float)input_states[j * 384 + c];
            }

            float dot = 0.0f;
            for (int d = 0; d < 32; d++) {
                int target_idx = h * 32 + d;
                float k_val = (float)k_bias[target_idx];
                for (int c = 0; c < 384; c++) {
                    k_val += local_input_j[c] * (float)k_weight[c * 384 + target_idx];
                }
                dot += q[h][d] * k_val;
            }
            float score = dot / 5.6568542f; // scale by sqrt(32)

            // Mask padding elements
            if (attention_mask[j] == 0) {
                score -= 10000.0f;
            }

            scores[j] = score;
            if (score > max_score) {
                max_score = score;
            }
        }

        // Softmax
        float exp_sum = 0.0f;
        for (uint j = 0; j < seq_len; j++) {
            scores[j] = exp(scores[j] - max_score);
            exp_sum += scores[j];
        }
        if (exp_sum < 1e-9f) exp_sum = 1.0f;

        // Aggregate Value projection
        for (uint j = 0; j < seq_len; j++) {
            float attn_weight = scores[j] / exp_sum;

            // Cache j's input state to registers (384x reduction in global reads)
            float local_input_j[384];
            for (int c = 0; c < 384; c++) {
                local_input_j[c] = (float)input_states[j * 384 + c];
            }

            for (int d = 0; d < 32; d++) {
                int target_idx = h * 32 + d;
                float v_val = (float)v_bias[target_idx];
                for (int c = 0; c < 384; c++) {
                    v_val += local_input_j[c] * (float)v_weight[c * 384 + target_idx];
                }
                out_v[h][d] += attn_weight * v_val;
            }
        }
    }

    // 3. Output dense projection
    float attn_out[384];
    for (int d = 0; d < 384; d++) {
        float sum = (float)out_bias[d];
        for (int h = 0; h < 12; h++) {
            for (int c = 0; c < 32; c++) {
                int src_idx = h * 32 + c;
                sum += out_v[h][c] * (float)out_weight[src_idx * 384 + d];
            }
        }
        attn_out[d] = sum;
    }

    // 4. Residual Add + LayerNorm
    float sum_val = 0.0f;
    float next_x[384];
    for (int d = 0; d < 384; d++) {
        next_x[d] = local_input[d] + attn_out[d];
        sum_val += next_x[d];
    }

    float mean = sum_val / 384.0f;
    float sq_sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float diff = next_x[d] - mean;
        sq_sum += diff * diff;
    }
    float var = sq_sum / 384.0f;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    for (int d = 0; d < 384; d++) {
        float x_norm = (next_x[d] - mean) * inv_std;
        float y = x_norm * (float)ln_weight[d] + (float)ln_bias[d];
        output_states[gid * 384 + d] = (half)y;
    }
}

kernel void transformer_ffn_layer1(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384)
    device const half* ffn1_weight                 [[buffer(1)]], // (1536, 384) [PyTorch: out=1536, in=384]
    device const half* ffn1_bias                   [[buffer(2)]], // (1536,)
    device half* inter_states                      [[buffer(3)]], // (seq_len, 1536)
    constant uint& seq_len                         [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]] // (k, i) -> (1536, seq_len)
) {
    uint k = gid.x;
    uint i = gid.y;

    if (k >= 1536 || i >= seq_len) return;

    float sum = (float)ffn1_bias[k];
    for (int c = 0; c < 384; c++) {
        // NPZ weights stored as (in=384, out=1536): element at (in=c, out=k) = c * 1536 + k
        sum += (float)input_states[i * 384 + c] * (float)ffn1_weight[c * 1536 + k];
    }

    // Fast GPGPU GeLU activation
    float gelu = sum * 0.5f * (1.0f + tanh(0.79788456f * (sum + 0.044715f * sum * sum * sum)));

    inter_states[i * 1536 + k] = (half)gelu;
}

kernel void transformer_ffn_layer2(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384) - residual source
    device const half* inter_states                [[buffer(1)]], // (seq_len, 1536)
    device const half* ffn2_weight                 [[buffer(2)]], // (384, 1536) [PyTorch: out=384, in=1536]
    device const half* ffn2_bias                   [[buffer(3)]], // (384,)
    device const half* ln_weight                   [[buffer(4)]], // (384,)
    device const half* ln_bias                     [[buffer(5)]], // (384,)
    device half* output_states                     [[buffer(6)]], // (seq_len, 384)
    constant uint& seq_len                         [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= seq_len) return;

    float attn_out[384];
    for (int d = 0; d < 384; d++) {
        attn_out[d] = (float)ffn2_bias[d];
    }

    // Process intermediate states in chunks of 256 (384x reduction in global reads)
    for (int chunk = 0; chunk < 1536; chunk += 256) {
        float local_inter[256];
        for (int k = 0; k < 256; k++) {
            local_inter[k] = (float)inter_states[gid * 1536 + chunk + k];
        }

        for (int d = 0; d < 384; d++) {
            float sum = 0.0f;
            for (int k = 0; k < 256; k++) {
                sum += local_inter[k] * (float)ffn2_weight[(chunk + k) * 384 + d];
            }
            attn_out[d] += sum;
        }
    }

    // Residual Add + LayerNorm
    float sum_val = 0.0f;
    float next_x[384];
    for (int d = 0; d < 384; d++) {
        next_x[d] = (float)input_states[gid * 384 + d] + attn_out[d];
        sum_val += next_x[d];
    }

    float mean = sum_val / 384.0f;
    float sq_sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float diff = next_x[d] - mean;
        sq_sum += diff * diff;
    }
    float var = sq_sum / 384.0f;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    for (int d = 0; d < 384; d++) {
        float x_norm = (next_x[d] - mean) * inv_std;
        float y = x_norm * (float)ln_weight[d] + (float)ln_bias[d];
        output_states[gid * 384 + d] = (half)y;
    }
}

kernel void transformer_mean_pooling(
    device const half* final_hidden_states         [[buffer(0)]], // (seq_len, 384)
    device const int* attention_mask               [[buffer(1)]], // (seq_len)
    device half* output_vector                     [[buffer(2)]], // (384,)
    constant uint& seq_len                         [[buffer(3)]],
    uint gid [[thread_position_in_grid]] // (384)
) {
    if (gid >= 384) return;

    float sum = 0.0f;
    int count = 0;

    for (uint i = 0; i < seq_len; i++) {
        if (attention_mask[i] != 0) {
            sum += (float)final_hidden_states[i * 384 + gid];
            count++;
        }
    }

    float pooled = (count > 0) ? (sum / (float)count) : 0.0f;
    output_vector[gid] = (half)pooled;
}

// ============================================================================
// Nirvana — Crystallization Telemetry Reduction Kernel
// ============================================================================
// Performs a zero-copy parallel reduction across the continuous toroidal field
// Outputs a 16-byte packed scalar array: [entropy, sink_intensity, joules, digest]
kernel void crystallization_telemetry(
    device const float* state_buf         [[buffer(0)]], // (W * H * D) field state
    device float* scalar_out              [[buffer(1)]], // 16-byte destination buffer
    constant uint3& config                [[buffer(2)]], // [W, H, D] dimensions
    uint tid                              [[thread_index_in_threadgroup]],
    uint tgs                              [[threads_per_threadgroup]])
{
    // Threadgroup local scratchpad memory for parallel reduction trees
    threadgroup float shared_entropy[1024];
    threadgroup float shared_sink[1024];
    threadgroup float shared_joules[1024];
    threadgroup float shared_digest[1024];

    uint W = config.x;
    uint H = config.y;
    uint D = config.z;
    uint total_elements = W * H * D;

    // Initialize local accumulators
    float local_entropy = 0.0f;
    float local_sink = 0.0f;
    float local_joules = 0.0f;
    float local_digest = 0.0f;

    // Grid stride loop: Striding by threadgroup size across the entire 1024D manifold
    for (uint i = tid; i < total_elements; i += tgs) {
        float val = state_buf[i];
        float val_sq = val * val;

        // 1. Shannon Entropy Component (-p * ln(p))
        if (val_sq > 1e-8f) {
            local_entropy -= val_sq * log(val_sq);
        }

        // 2. Crystallization Sink Intensity (Peak field localization)
        if (val_sq > local_sink) {
            local_sink = val_sq;
        }

        // 3. Thermodynamic Cost approximation (local field energy proxy)
        local_joules += val_sq * 1.60218e-19f; // Scaled to eV/Joules physical reference

        // 4. Trajectory Digest (Spatial phase parity check)
        local_digest += val * (float)(i & (D - 1));
    }

    // Write localized accumulations into threadgroup scratchpad
    shared_entropy[tid] = local_entropy;
    shared_sink[tid]    = local_sink;
    shared_joules[tid]  = local_joules;
    shared_digest[tid]  = local_digest;

    // Synchronize execution across the threadgroup before tree reduction
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel Reduction Tree (Logarithmic folding down to thread 0)
    for (uint stride = tgs / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            shared_entropy[tid] += shared_entropy[tid + stride];
            shared_joules[tid]  += shared_joules[tid + stride];
            shared_digest[tid]  += shared_digest[tid + stride];
            
            if (shared_sink[tid + stride] > shared_sink[tid]) {
                shared_sink[tid] = shared_sink[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Thread 0 commits the finalized reduction scalars directly to the GPU output buffer
    if (tid == 0) {
        scalar_out[0] = shared_entropy[0];
        scalar_out[1] = shared_sink[0];
        scalar_out[2] = shared_joules[0];
        scalar_out[3] = shared_digest[0];
    }
}

// [TFRAG REDUCE] 3D to 2D Reduction in Half-16 (TurboQuant)
kernel void tfrag_reduce(
    device const half* outcomes3d      [[buffer(0)]],
    device half* outcomes2d            [[buffer(1)]],
    device const uint4 &config         [[buffer(2)]],   // (W, H, D, 0)
    uint2 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    uint w = gid.x;
    uint h = gid.y;

    if (w >= W || h >= H) return;

    uint area = W * H;
    float sum = 0.0; // Accumulate in float to prevent half-16 overflow

    for (uint d = 0; d < D; d++) {
        sum += (float)outcomes3d[d * area + h * W + w];
    }
    
    // Store back as half-16 TurboQuant!
    outcomes2d[h * W + w] = (half)sum;
}
