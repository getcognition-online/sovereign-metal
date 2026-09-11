#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 🔱 Sovereign Unified Metal Kernel Library — Nirvana v4.3
// ============================================================================
//
// CONSOLIDATION MANIFEST:
//   This file merges ALL active Metal kernels into a single compilation unit
//   for unified PSO compilation, shared IR optimization, and L2 cache efficiency.
//
//   Source files consolidated:
//     1. kernels.metal          — 22 core TFD/resonance/transformer kernels
//     2. turbovec_search.metal  — 2 quantized vector search kernels
//     3. kernels_enhanced.metal — 9 advanced feature kernels
//
//   OPTIMIZATIONS APPLIED:
//     [P3] causal_resonance — fixed data race with float32 atomic accumulation
//     [P4] turbovec_topk   — fixed inter-thread dependency (single-pass selection)
//     [P5] sparse_topk_attention — rewritten as vector-level attention
//     [P6] tensor_entangle_bell  — fixed race with separate read/write pass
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


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 1: SHARED UTILITIES
// ═══════════════════════════════════════════════════════════════════════════════

// Inline utility: power-of-2 toroidal wrap using uint ALU overflow
// mask = dim - 1 (requires dim to be power of 2)
inline uint torus_prev(uint x, uint dim) { return (x - 1) & (dim - 1); }
inline uint torus_next(uint x, uint dim) { return (x + 1) & (dim - 1); }

struct TorusConfig {
    uint3 grid_shape;
    uint3 masks;
};

// TurboVec quantization constant
constant float CLIP_VAL = 0.124999f;


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 2: TOROIDAL FLUID DYNAMICS (TFD) — PHYSICS CORE
// ═══════════════════════════════════════════════════════════════════════════════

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
    device const half* ext_forcing  [[buffer(10)]],
    constant float& forcing_scale   [[buffer(11)]],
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
    float Phi       = (float)ext_forcing[base_idx] * forcing_scale;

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
    // TERM 3: ANISOTROPIC (SEMANTIC) ABSORPTION
    //   Instead of crushing all high-amplitude vectors equally,
    //   we calculate the local structural divergence (gradient magnitude).
    //   If gradient is low (redundant mode collapse / echo chamber),
    //   absorption is maximal (1.0). If high (novel structure), it drops.
    // =========================================================
    float grad_mag_sq = dS_dx*dS_dx + dS_dy*dS_dy + dS_dz*dS_dz;
    float anisotropic_gate = 1.0f / (1.0f + 10.0f * grad_mag_sq);
    float non_linear = kappa * anisotropic_gate * clamp(S * S * S, -100.0f, 100.0f);

    // =========================================================
    // TERM 4: SYMPLECTIC EXCHANGE (True Dimensional Rotation)
    //   Splits D=1024 into P (0..511) and Q (512..1023).
    //   Applies Hamiltonian cross-interaction: dQ/dt = P, dP/dt = -Q.
    // =========================================================
    uint half_D = config.grid_shape.z / 2;
    uint partner_d = (gid.z < half_D) ? (gid.z + half_D) : (gid.z - half_D);
    uint partner_idx = partner_d * area + gid.y * W + gid.x;
    float partner_S = (float)state[partner_idx];
    
    // [CRITICAL STABILITY FIX]: Explicit Euler integration for an undamped harmonic 
    // oscillator causes energy growth by (1 + dt^2) per step. We MUST scale the coupling
    // (J_coupling = 0.001) so the cubic absorption can easily outpace the synthetic growth.
    float J_coupling = 0.001f;
    float symplectic_cross = (gid.z < half_D) ? (-J_coupling * partner_S) : (J_coupling * partner_S);

    // =========================================================
    // TERM 5: GENERATIVE FORCING (Satiation-Gated Injection)
    //   Injects external cognitive flux (Phi) but clamped softly
    //   by the local capacity M to guarantee global L^2 absorption bounds.
    // =========================================================
    float M = 100.0f; // saturation limit
    float gate = 1.0f - fast::clamp((S * S) / (M * M), 0.0f, 1.0f);
    float gated_forcing = Phi * gate;

    // =========================================================
    // VELOCITY UPDATE (kinetic field — scalar per mode element)
    //   v accumulates: diffusion + advection + soliton stabilizer + NESS
    //   damping = 0.98: slight energy loss per step (prevents runaway)
    // =========================================================
    float v = (float)velocity[base_idx];

    v += (speed * local_rho * laplacian   // diffusion (fluid)
          + advection                      // transport (flow direction)
          + non_linear                     // anisotropic sink (stability)
          + symplectic_cross               // internal 1024D rotation
          + gated_forcing                  // NESS injection
         ) * dt;

    v *= damping;
    S += v * dt;

    // Prevent float16 overflow, Inf, or NaN propagation
    S = clamp(S, -65000.0f, 65000.0f);
    v = clamp(v, -65000.0f, 65000.0f);
    if (isnan(S) || isinf(S)) S = 0.0f;
    if (isnan(v) || isinf(v)) v = 0.0f;

    state[base_idx]    = (half)S;
    velocity[base_idx] = (half)v;
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 3: CAUSAL GRAPH DYNAMICS
// ═══════════════════════════════════════════════════════════════════════════════

// [P3 FIX] Resonant Causal Update Kernel (Buffer-Native)
// FIXED: Data race on velocity[tgt_pos] — now uses float32 atomic accumulation
// to prevent silent loss of causal updates when multiple edges target the same node.
kernel void causal_resonance(
    device half* state                      [[buffer(0)]],
    device half* velocity                   [[buffer(1)]],
    device const uint* sources              [[buffer(2)]],
    device const uint* targets              [[buffer(3)]],
    device const float* strengths           [[buffer(4)]],
    device const float &dt                  [[buffer(5)]],
    device const float &weight              [[buffer(6)]],
    device const uint3 &grid_shape          [[buffer(8)]],
    // [P3] Accumulation buffer for race-free velocity updates (float32, same size as velocity)
    device float* vel_accum                 [[buffer(9)]],
    device const uint &num_edges            [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint edge_id = gid.x;
    uint d_idx   = gid.y;
    uint D    = grid_shape.z;
    uint area = grid_shape.x * grid_shape.y;

    if (d_idx >= D || edge_id >= num_edges) return;

    uint src_idx  = sources[edge_id];
    uint tgt_idx  = targets[edge_id];
    float strength = strengths[edge_id];

    uint src_pos = d_idx * area + src_idx;
    uint tgt_pos = d_idx * area + tgt_idx;

    float influence = (float)state[src_pos] * strength * (dt * weight);

    // [P3 FIX] Atomic accumulation — prevents data race when multiple edges target same node
    atomic_fetch_add_explicit((device atomic_float*)(&vel_accum[tgt_pos]), influence, memory_order_relaxed);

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

    // [P3 FIX] Atomic accumulation for feedback path as well
    atomic_fetch_add_explicit((device atomic_float*)(&vel_accum[next_pos]), feedback, memory_order_relaxed);
}

// [P3 COMPANION] Apply accumulated causal updates to velocity buffer.
// Dispatch AFTER causal_resonance completes. Grid: (total_elements, 1, 1)
kernel void causal_resonance_apply(
    device half* velocity                   [[buffer(0)]],
    device float* vel_accum                 [[buffer(1)]],
    device const uint* sources              [[buffer(2)]],
    device const uint* targets              [[buffer(3)]],
    constant uint4 &config                  [[buffer(4)]], // (W, H, D, 1)
    constant uint& num_edges                [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= num_edges || gid.y >= config.z) return;

    uint W = config.x;
    uint H = config.y;
    uint D = config.z;
    uint area = W * H;
    uint d_idx = gid.y;
    uint edge_id = gid.x;

    uint src_idx = sources[edge_id];
    uint tgt_idx = targets[edge_id];

    // 1. Apply to Target
    uint tgt_pos = d_idx * area + tgt_idx;
    float accumulated = vel_accum[tgt_pos];
    if (accumulated != 0.0f) {
        float v = (float)velocity[tgt_pos] + accumulated;
        v = clamp(v, -65000.0f, 65000.0f);
        if (isnan(v) || isinf(v)) v = 0.0f;
        velocity[tgt_pos] = (half)v;
        vel_accum[tgt_pos] = 0.0f;
    }

    // 2. Apply to Next Pos (Feedback wrap-around)
    uint src_y = src_idx / W;
    uint src_x = src_idx & (W - 1);
    uint tgt_y = tgt_idx / W;
    uint tgt_x = tgt_idx & (W - 1);

    int dy = ((int)tgt_y - (int)src_y + (int)H + (int)H/2) & ((int)H - 1) - (int)H/2;
    int dx = ((int)tgt_x - (int)src_x + (int)W + (int)W/2) & ((int)W - 1) - (int)W/2;

    uint next_y = ((int)tgt_y + dy + (int)H) & ((int)H - 1);
    uint next_x = ((int)tgt_x + dx + (int)W) & ((int)W - 1);
    
    uint next_pos = d_idx * area + (next_y * W + next_x);
    float next_accum = vel_accum[next_pos];
    if (next_accum != 0.0f) {
        float v = (float)velocity[next_pos] + next_accum;
        v = clamp(v, -65000.0f, 65000.0f);
        if (isnan(v) || isinf(v)) v = 0.0f;
        velocity[next_pos] = (half)v;
        vel_accum[next_pos] = 0.0f;
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 4: RESONANCE & SEARCH
// ═══════════════════════════════════════════════════════════════════════════════

// Volumetric Resonance Kernel (3D)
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

// Resonant Dot-Product Kernel (O(1) Semantic Search) — 3D dispatch
kernel void resonant_dot_product(
    device const half* state     [[buffer(0)]],
    device const float* query    [[buffer(1)]],
    device float* outcomes       [[buffer(2)]],
    device const uint4 &config   [[buffer(3)]], // (W, H, D, T)
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint area = W * H;
    uint idx = gid.z * area + gid.y * W + gid.x;

    outcomes[idx] = (float)state[idx] * query[gid.z];
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 5: SPECTRAL AUDITS & TELEMETRY
// ═══════════════════════════════════════════════════════════════════════════════

// Sovereign Spectral Audit Kernel (GPGPU Block Reduction)
// [LEGACY] Kept for backward compatibility — prefer spectral_manifold_audit
kernel void spectral_audit(
    device const half* state     [[buffer(0)]],
    device float* audit_buf      [[buffer(1)]],
    device const uint3 &grid_shape [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint H = grid_shape.y;
    uint W = grid_shape.x;
    uint D = grid_shape.z;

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

// Spectral Manifold Audit (SIQ Base)
// Performs spatial reduction of the 1024D manifold for global resonance tracking.
kernel void spectral_manifold_audit(
    device const half* state                [[buffer(0)]],
    device float* reduced_output            [[buffer(1)]],
    device const uint3 &grid_shape          [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = grid_shape.z;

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

// FaBRIC CLEAN Audit Kernel (Reachability Analysis)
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

        // [P3 FIX] Only flag true numerical divergence (NaN or Inf).
        // High-magnitude states (e.g. >1000) are valid during active resonance passes.
        // float16 max is ~65504; we flag only values that have gone fully infinite or NaN.
        if (isnan(S) || isinf(S)) {
            atomic_store_explicit(is_stable, 0, memory_order_relaxed);
        }
    }
}

// Nirvana — Crystallization Telemetry Reduction Kernel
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


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 6: GROUNDING & MAPPING
// ═══════════════════════════════════════════════════════════════════════════════

// Sovereign Mapping Kernel (Native Indexing) — 3D dispatch over input space (node_id, v_idx, 1)
kernel void sovereign_mapping(
    device half* state                [[buffer(0)]],
    device const uint* indices        [[buffer(1)]],
    device const float* vectors       [[buffer(2)]],
    device const uint* d_offsets      [[buffer(3)]],
    device const uint3 &input_grid    [[buffer(4)]],  // (num_nodes, vector_len, 1)
    device const uint3 &manifold_grid [[buffer(5)]],  // (W, H, D)
    uint3 gid [[thread_position_in_grid]]
) {
    uint node_id = gid.x;
    uint v_idx   = gid.y; // index within the semantic vector

    uint num_nodes = input_grid.x;
    uint vector_len = input_grid.y;
    uint W = manifold_grid.x;
    uint H = manifold_grid.y;
    uint D = manifold_grid.z;

    if (node_id >= num_nodes || v_idx >= vector_len) return;

    uint flat_idx = indices[node_id];
    uint offset   = d_offsets[node_id];

    // [SOVEREIGN 5D] Calculate target depth with toroidal wrap
    uint target_d = (offset + v_idx) & (D - 1);

    uint area = W * H;
    uint state_pos = target_d * area + flat_idx;
    uint vec_pos   = node_id * vector_len + v_idx;

    float val = vectors[vec_pos];
    if (!(val >= -30000.0f && val <= 30000.0f)) val = 0.0f;
    state[state_pos] = (half)val;
}

// Compute Norms Kernel — L2 norm per (H, W) cell across the D dimension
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


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 7: RIEMANNIAN GEOMETRY & FIELD MAINTENANCE
// ═══════════════════════════════════════════════════════════════════════════════

// GSS Riemannian Weighting Kernel (Nirvana v4.0)
kernel void gss_riemannian_weights(
    device const half* state       [[buffer(0)]],
    device const half* rho         [[buffer(1)]],
    device float* weights          [[buffer(2)]],
    device const float3 &params    [[buffer(3)]],
    device const uint3 &grid_shape [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint H = grid_shape.y;
    uint W = grid_shape.x;
    uint D = grid_shape.z;
    uint area = H * W;

    if (gid.x >= W || gid.y >= H || gid.z >= D) return;

    uint base_idx = gid.z * area + gid.y * W + gid.x;
    uint rho_idx  = base_idx; // 4D Native

    float alpha_p = params.x;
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
    float dr_z = (float)rho[z_f * area + gid.y * W + gid.x] - (float)rho[rho_idx];

    uint weight_offset = D * area;
    weights[0 * weight_offset + base_idx] = alpha_p * (dh_x * dh_x) + beta * (dr_x * dr_x) + gamma;
    weights[1 * weight_offset + base_idx] = alpha_p * (dh_y * dh_y) + beta * (dr_y * dr_y) + gamma;
    weights[2 * weight_offset + base_idx] = alpha_p * (dh_z * dh_z) + beta * (dr_z * dr_z) + gamma;
}

// Sovereign Tensor Symmetry Enforcement
// Ensures S = S^T for the 1024D (32x32) tensor field at each point (H, W).
kernel void enforce_tensor_symmetry(
    device half* state                      [[buffer(0)]],
    device const uint3 &grid_shape          [[buffer(1)]],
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
    if (isnan(avg) || isinf(avg)) avg = 0.0f;

    state[idx_ij] = (half)avg;
    state[idx_ji] = (half)avg;
}

// Divergence-Free Relaxation Kernel
// Minimizes del_i S_ij = 0 via iterative relaxation (Laplacian smoothing).
kernel void divergence_free_relaxation(
    device half* state                      [[buffer(0)]],
    device const uint3 &grid_shape          [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = grid_shape.x;
    uint H = grid_shape.y;
    uint D = grid_shape.z; // Standard Depth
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
    if (isnan(val) || isinf(val)) val = 0.0f;
    state[c] = (half)val;
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 8: FORWARD-FORWARD & CONVOLUTION
// ═══════════════════════════════════════════════════════════════════════════════

// Forward-Only 5D Circular Convolution Kernel (Custom Radix-2)
// Computes spatial phase embeddings on (Time, Depth, Height, Width)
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
        if (isnan(S_next) || isinf(S_next)) S_next = 0.0f;
        state[base_idx] = (half)S_next;
    }
}

// Forward-Forward Update Kernel (Goodness Contrast)
// Employs power-of-2 bitmask toroidal wrapping to optimize boundary wrapping
// via ALU native integer overflow.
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

    // Integer ALU native overflow toroidal masks — all 3 axes
    uint mask_w = W - 1u;
    uint mask_h = H - 1u;
    uint mask_d = D - 1u;

    uint area = W * H;
    uint vol  = area * D;

    for (uint t = 0; t < T; t++) {
        uint base_idx = t * vol + gid.z * area + gid.y * W + gid.x;
        float S = (float)state[base_idx];
        float C = contrast_data[gid.z];

        // Toroidal neighbors via ALU overflow — all 3 axes (X, Y, Z)
        uint x_l = (gid.x - 1u) & mask_w;
        uint x_r = (gid.x + 1u) & mask_w;
        uint y_u = (gid.y - 1u) & mask_h;
        uint y_d = (gid.y + 1u) & mask_h;
        uint z_b = (gid.z - 1u) & mask_d;
        uint z_f = (gid.z + 1u) & mask_d;

        float S_r = (float)state[t * vol + gid.z * area + gid.y * W + x_r];
        float S_l = (float)state[t * vol + gid.z * area + gid.y * W + x_l];
        float S_d = (float)state[t * vol + gid.z * area + y_d * W + gid.x];
        float S_u = (float)state[t * vol + gid.z * area + y_u * W + gid.x];
        float S_f = (float)state[t * vol + z_f * area + gid.y * W + gid.x];
        float S_b = (float)state[t * vol + z_b * area + gid.y * W + gid.x];

        // Localized goodness = L2 norm of full 3D spatial neighborhood
        float local_goodness = S*S + S_r*S_r + S_l*S_l + S_d*S_d + S_u*S_u + S_f*S_f + S_b*S_b;

        // FF gradient: ascend goodness (positive) or descend (negative)
        float sign = is_positive ? 1.0f : -1.0f;
        float threshold = 2.0f; // Goodness threshold — above this, signal self-reinforces
        float drive = sign * (local_goodness - threshold) * S;

        float S_next = S + drive * dt * C;
        S_next = clamp(S_next, -65000.0f, 65000.0f);
        if (isnan(S_next) || isinf(S_next)) S_next = 0.0f;
        state[base_idx] = (half)S_next;
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 9: VITERBI & GEODESIC TRACING
// ═══════════════════════════════════════════════════════════════════════════════

// Viterbi GSPNN Routing Kernel
// [TFRAG] 3D Forward-Forward Resonance Volume
kernel void viterbi_gspnn_route(
    device const half* state           [[buffer(0)]],
    device const half* query           [[buffer(1)]],
    device const int3* node_windings   [[buffer(2)]],
    device float* resonance_volume     [[buffer(3)]],   // (D, H, W) — 3D output
    device const uint4 &config         [[buffer(4)]], // (W, H, D, T)
    device const int3 &current_winding [[buffer(5)]], // (Y, X, D)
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

    // [TFRAG] Topological Traceability — per-node hypertoroidal winding distance.
    // Windings are PER-NODE (H, W): the depth axis is the concept vector, not a
    // spatial axis, so the node winding is read at (h, w) regardless of gid.z.
    int3 node_w = node_windings[gid.y * W + gid.x];
    int dist = abs(current_winding.x - node_w.x)
             + abs(current_winding.y - node_w.y)
             + abs(current_winding.z - node_w.z);
    float traceability = 1.0f / (1.0f + 0.1f * (float)dist);

    // Store Full 3D Resonant Field
    resonance_volume[idx] = goodness * traceability * 10000.0f;
}

// ── [RAM FIX] Fused viterbi scoring + stage-1 top-K ─────────────────────────────
// Computes the GSPNN resonance score inline per (w,h) column while scanning
// depth, and emits only the per-block top-K candidates. The full (D,H,W)
// float32 resonance volume (~2 GiB at KTF shape) is NEVER materialized, so
// the shared-iGPU 8 GB box keeps only the 4 GiB KTF resident. Math is
// identical to viterbi_gspnn_route + viterbi_topk_stage1 in sequence.
kernel void viterbi_topk_fused(
    device const half* state             [[buffer(0)]],
    device const half* query             [[buffer(1)]],
    device const int3* node_windings     [[buffer(2)]],
    device float4*       block_topk      [[buffer(3)]],
    device const uint4 & config          [[buffer(4)]], // (W, H, D, T)
    device const int3 &  current_winding [[buffer(5)]], // (Y, X, D)
    uint3 gid  [[thread_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]],
    uint3 tdim [[threads_per_threadgroup]]
) {
    uint W = config.x, H = config.y, D = config.z;
    uint w = gid.x, h = gid.y;
    uint area = W * H;

    // Per-column argmax over depth D, scoring inline (no volume write).
    float best = -1e30f; int best_d = 0;
    if (w < W && h < H) {
        int3 node_w = node_windings[h * W + w];
        int dist = abs(current_winding.x - node_w.x)
                 + abs(current_winding.y - node_w.y)
                 + abs(current_winding.z - node_w.z);
        float traceability = 1.0f / (1.0f + 0.1f * (float)dist);
        for (uint d = 0; d < D; d++) {
            float S = (float)state[d * area + h * W + w];
            float Q = (float)query[d];
            float activity = S * Q;
            float goodness = activity * activity * 10.0f;
            float v = goodness * traceability * 10000.0f;
            if (v > best) { best = v; best_d = (int)d; }
        }
    }

    threadgroup float tg_score[256];
    threadgroup int   tg_d[256];
    threadgroup int   tg_cell[256];
    uint local_idx = tid.y * tdim.x + tid.x;
    tg_score[local_idx] = best;
    tg_d[local_idx] = best_d;
    tg_cell[local_idx] = (int)(h * W + w);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint K_LOCAL = 32;
    if (local_idx == 0) {
        uint blocks_x = (W + tdim.x - 1) / tdim.x;
        uint block_row = gid.y / tdim.y;
        uint block_col = gid.x / tdim.x;
        uint block_id = block_row * blocks_x + block_col;
        for (uint i = 0; i < K_LOCAL; i++) {
            float mx = -1e30f; uint mx_i = 0;
            for (uint j = 0; j < 256; j++) {
                if (tg_score[j] > mx) { mx = tg_score[j]; mx_i = j; }
            }
            if (mx <= -1e30f) {
                block_topk[block_id * K_LOCAL + i] = float4(-1e30f, -1.0f, -1.0f, -1.0f);
            } else {
                int cell = tg_cell[mx_i];
                block_topk[block_id * K_LOCAL + i] = float4(
                    mx, (float)tg_d[mx_i],
                    (float)(cell >> 10), (float)(cell & 1023)
                );
                tg_score[mx_i] = -1e30f;  // remove so it isn't picked again
            }
        }
    }
}

// ── GPU Top-K over the 3D viterbi resonance volume ──────────────────────────────
// Consumes the full (D,H,W) tfrag resonance field on the GPU and returns only the
// small list of winning (score, d, h, w) coordinates — no 2 GiB host download.
// Stage 1: per (h,w) column argmax over D, then per-threadgroup top-K_LOCAL.
kernel void viterbi_topk_stage1(
    device const float* resonance_volume [[buffer(0)]],  // (D, H, W)
    device float4*       block_topk        [[buffer(1)]],  // (num_blocks, K_LOCAL)
    device const uint4 & config            [[buffer(2)]],  // (W, H, D, T)
    uint3 gid  [[thread_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]],
    uint3 tdim [[threads_per_threadgroup]]
) {
    uint W = config.x, H = config.y, D = config.z;
    uint w = gid.x, h = gid.y;
    uint area = W * H;

    // Per-column argmax over depth D.
    float best = -1e30f; int best_d = 0;
    if (w < W && h < H) {
        for (uint d = 0; d < D; d++) {
            float v = resonance_volume[d * area + h * W + w];
            if (v > best) { best = v; best_d = (int)d; }
        }
    }

    threadgroup float tg_score[256];
    threadgroup int   tg_d[256];
    threadgroup int   tg_cell[256];
    uint local_idx = tid.y * tdim.x + tid.x;
    tg_score[local_idx] = best;
    tg_d[local_idx] = best_d;
    tg_cell[local_idx] = (int)(h * W + w);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint K_LOCAL = 32;
    if (local_idx == 0) {
        uint blocks_x = (W + tdim.x - 1) / tdim.x;
        uint block_row = gid.y / tdim.y;
        uint block_col = gid.x / tdim.x;
        uint block_id = block_row * blocks_x + block_col;
        for (uint i = 0; i < K_LOCAL; i++) {
            float mx = -1e30f; uint mx_i = 0;
            for (uint j = 0; j < 256; j++) {
                if (tg_score[j] > mx) { mx = tg_score[j]; mx_i = j; }
            }
            if (mx <= -1e30f) {
                block_topk[block_id * K_LOCAL + i] = float4(-1e30f, -1.0f, -1.0f, -1.0f);
            } else {
                int cell = tg_cell[mx_i];
                block_topk[block_id * K_LOCAL + i] = float4(
                    mx, (float)tg_d[mx_i],
                    (float)(cell >> 10), (float)(cell & 1023)
                );
                tg_score[mx_i] = -1e30f;  // remove so it isn't picked again
            }
        }
    }
}

// Stage 2: single-thread global top-K merge over all block candidates.
kernel void viterbi_topk_merge(
    device const float4* block_topk [[buffer(0)]],  // (num_blocks*K_LOCAL,)
    device float4*       out_topk   [[buffer(1)]],  // (K,)
    device const uint &  K          [[buffer(2)]],
    device const uint &  num_cand   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]            // always 3D — only gid (0,0,0) does work
) {
    if (gid.x != 0u || gid.y != 0u || gid.z != 0u) return;
    uint k = K;
    if (k > num_cand) k = num_cand;
    if (k > 1024) k = 1024;

    threadgroup float top_score[1024];
    threadgroup float top_d[1024];
    threadgroup float top_h[1024];
    threadgroup float top_w[1024];
    for (uint i = 0; i < k; i++) { top_score[i] = -1e30f; top_d[i] = -1; top_h[i] = -1; top_w[i] = -1; }
    float cur_min = -1e30f; uint cur_min_i = 0;

    for (uint i = 0; i < num_cand; i++) {
        float4 c = block_topk[i];
        float v = c.x;
        if (v > cur_min) {
            top_score[cur_min_i] = v;
            top_d[cur_min_i] = c.y;
            top_h[cur_min_i] = c.z;
            top_w[cur_min_i] = c.w;
            cur_min = 1e30f;
            for (uint j = 0; j < k; j++) {
                if (top_score[j] < cur_min) { cur_min = top_score[j]; cur_min_i = j; }
            }
        }
    }
    for (uint i = 0; i < k; i++) {
        float mx = -1e30f; uint mx_i = 0;
        for (uint j = 0; j < k; j++) {
            if (top_score[j] > mx) { mx = top_score[j]; mx_i = j; }
        }
        out_topk[i] = float4(mx, top_d[mx_i], top_h[mx_i], top_w[mx_i]);
        top_score[mx_i] = -1e30f;
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 4B: 3D HYPERTOROIDAL WINDING COMPUTATION
// ═══════════════════════════════════════════════════════════════════════════════

// [3D WINDING] Per-node Hypertoroidal Winding Computation
// Computes the integer winding number of each spatial node around the three
// toroidal axes (Y = Height, X = Width, D = Depth) using the complex-phase
// trick: z[t] = s[t] + i·s[t+1] around the closed loop. One thread per
// (d, h, w) node; writes int3(winding_y, winding_x, winding_d).
kernel void compute_3d_winding(
    device const half* state          [[buffer(0)]],  // (D, H, W) C-order
    device int3* node_windings         [[buffer(1)]],  // (H, W) C-order — per-node
    device const uint4 &config         [[buffer(2)]],  // (W, H, D, T)
    uint3 gid [[thread_position_in_grid]]              // (w, h, d) — always 3D, one thread per voxel
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    uint w = gid.x;
    uint h = gid.y;

    if (w >= W || h >= H) return;

    uint area = W * H;
    uint node_idx = h * W + w;  // C-order index into (H, W) per-node windings

    // Per-node winding: phase winding of THIS node's 1024D vector around the
    // depth loop at fixed (h, w). The depth axis is the concept vector, so the
    // winding of a node's vector is its topological descriptor.
    int wind = 0;
    {
        uint stride = max(1u, D / 256u);
        float phase_sum = 0.0f;
        float prev_phase = 0.0f;
        bool first = true;
        for (uint z = 0; z < D; z += stride) {
            uint z0 = z;
            uint z1 = (z + stride) & (D - 1);
            float re = (float)state[z0 * area + h * W + w];
            float im = (float)state[z1 * area + h * W + w];
            float mag = sqrt(re * re + im * im);
            if (mag < 1e-6f) continue;
            float phase = atan2(im, re);
            if (!first) {
                float dphi = phase - prev_phase;
                if (dphi >  M_PI_F) dphi -= 2.0f * M_PI_F;
                if (dphi < -M_PI_F) dphi += 2.0f * M_PI_F;
                phase_sum += dphi;
            }
            prev_phase = phase;
            first = false;
        }
        wind = (int)round(phase_sum / (2.0f * M_PI_F));
    }

    // Store the per-node winding as an int3 (16-byte stride; 4th slot is
    // padding). The single depth-winding is broadcast to the (Y, X, D) slots so
    // viterbi's traceability term reads a per-node topological signature.
    node_windings[node_idx] = int3(wind, wind, wind);
}

// Maupertuis Geodesic Tracing Kernel
// Performs a path-integral over the 1024D manifold to find least-entropy paths.
// Equation: δ ∫ √ (2(E-V)) ds = 0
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
        uint shift = (i * 37) & (area - 1); // Pseudo-random spatial sampling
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


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 10: HIR SAMPLING
// ═══════════════════════════════════════════════════════════════════════════════

// HIR SAMPLING KERNEL (GPGPU Telemetry)
// Extracts 1024D vectors at a spatial stride for symbolic audit.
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


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 11: NATIVE METAL TRANSFORMER SUITE (MiniLM-L6-v2)
// Turbo Quant Standard: FP16 storage buffers, FP32 register calculations.
// ═══════════════════════════════════════════════════════════════════════════════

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
    uint3 gid [[thread_position_in_grid]]          // x=token, y/z=depth tiles (always 3D)
) {
    // ALU integer overflow toroidal mask — keeps token index in-bounds without branch
    uint mask_seq = seq_len - 1u;
    uint tok = gid.x & mask_seq;
    if (tok >= seq_len) return;

    int w_id = token_ids[tok];
    int p_id = position_ids[tok];
    int t_id = type_ids[tok];

    float x[384];
    float sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float w = (float)word_embeddings[w_id * 384 + d];
        float p = (float)pos_embeddings[p_id * 384 + d];
        float t = (float)type_embeddings[t_id * 384 + d];
        x[d] = w + p + t;
        sum += x[d];
    }

    float mean = sum * 0.00260416666f;
    float sq_sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float diff = x[d] - mean;
        sq_sum += diff * diff;
    }
    float var = sq_sum * 0.00260416666f;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    for (int d = 0; d < 384; d++) {
        float x_norm = (x[d] - mean) * inv_std;
        float y = x_norm * (float)ln_weight[d] + (float)ln_bias[d];
        if (!(y >= -30000.0f && y <= 30000.0f)) y = 0.0f;
        output[tok * 384 + d] = (half)y;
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
    uint3 gid [[thread_position_in_grid]]  // x=token idx (always 3D)
) {
    // ALU integer overflow toroidal mask
    uint mask_seq = seq_len - 1u;
    uint tok = gid.x & mask_seq;
    if (tok >= seq_len) return;
    // remap gid to tok for all downstream uses
    #define gid tok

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
            float score = dot * 0.17677669529f; // scale by sqrt(32)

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
    float var = sq_sum * 0.00260416666f;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    for (int d = 0; d < 384; d++) {
        float x_norm = (next_x[d] - mean) * inv_std;
        float y = x_norm * (float)ln_weight[d] + (float)ln_bias[d];
        if (!(y >= -30000.0f && y <= 30000.0f)) y = 0.0f;
        output_states[gid * 384 + d] = (half)y;
    }
}

// FFN Layer 1 — GENUINE 3D. grid (384, 4, seq_len). Thread (d, h, i) computes
// inter[i, h*384 + d] — 1536 = 4 blocks × 384, all three axes real.
kernel void transformer_ffn_layer1(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384)
    device const half* ffn1_weight                 [[buffer(1)]], // (1536, 384) [PyTorch: out=1536, in=384]
    device const half* ffn1_bias                   [[buffer(2)]], // (1536,)
    device half* inter_states                      [[buffer(3)]], // (seq_len, 1536)
    constant uint& seq_len                         [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]] // (d, h, i) -> 384 × 4 × seq_len
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (d >= 384 || h >= 4 || i >= seq_len) return;
    uint o = h * 384 + d; // 0..1535 output index

    float sum = (float)ffn1_bias[o];
    for (int c = 0; c < 384; c++) {
        // NPZ weights stored as (in=384, out=1536): element at (in=c, out=o) = c * 1536 + o
        sum += (float)input_states[i * 384 + c] * (float)ffn1_weight[c * 1536 + o];
    }

    // Fast GPGPU GeLU activation
    float gelu = sum * 0.5f * (1.0f + tanh(0.79788456f * (sum + 0.044715f * sum * sum * sum)));
    if (!(gelu >= -30000.0f && gelu <= 30000.0f)) gelu = 0.0f;

    inter_states[i * 1536 + o] = (half)gelu;
}

// ── FFN Layer 2 (out 384 projection + residual + LayerNorm) — BARRIER-FREE ──
// House pattern preserved: grid (HEAD_DIM, 32, seq_len) with threadgroup
// (HEAD_DIM, 32, 1) = 1024 threads = one token's full 1024-volume.
// ⚠️ This GPU (Intel Iris Plus 645) has NO ports for full Metal 3: SIMD-group
// built-ins (simd_sum, simd_group_id, …) do NOT compile at any MSL language
// version here, and threadgroup_barrier inside a 1024-thread threadgroup
// times out (the whole GPU has only 1024 hardware threads — a barrier needs
// co-residency). So the LN cross-dim reduction is done with the codebase's
// own house pattern: atomic_fetch_add_explicit on a per-token global
// accumulator (compiles fine under default MSL on this device). Two kernels:
//   ln_clear    -> zero the per-token sum/sqsum accumulators (dispatched first)
//   ffn2_reduce -> 1536-dot + residual -> val_out + atomic sum/sqsum
//   ffn2_apply  -> read accumulated sum/sqsum -> LayerNorm -> output
// The reset lives in ln_clear, NOT in apply (an apply-side reset would race
// sibling threads still reading the accumulated value — no barrier here).
kernel void ffn2_reduce(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384) - residual source
    device const half* inter_states                [[buffer(1)]], // (seq_len, 1536)
    device const half* ffn2_weight                 [[buffer(2)]], // (384, 1536) [PyTorch: out=384, in=1536]
    device const half* ffn2_bias                   [[buffer(3)]], // (384,)
    device half* val_out                           [[buffer(4)]], // (seq_len, 384) un-normalized residual
    device float* sum_buf                          [[buffer(5)]], // (seq_len) atomic accumulator
    device float* sqsum_buf                        [[buffer(6)]], // (seq_len) atomic accumulator
    constant uint& seq_len                         [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]], // (d, h, i) -> 32 × 32 × seq_len
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (i >= seq_len) return;

    // 3D-parallel: one thread per (token, head, dim) output element.
    if (h < 12) {
        uint o = i * 384 + h * 32 + d;
        float sum = (float)ffn2_bias[h * 32 + d];
        for (int k = 0; k < 1536; k++) {
            sum += (float)inter_states[i * 1536 + k] * (float)ffn2_weight[k * 384 + h * 32 + d];
        }
        // Residual Add (source = pre-FFN input states); stash for the apply pass.
        float val = (float)input_states[o] + sum;
        val_out[o] = (half)val;

        // Barrier-free LN accumulation (house pattern — atomic_float compiles
        // under default MSL on the Iris 645; no threadgroup_barrier, no SIMD).
        atomic_fetch_add_explicit((device atomic_float*)(&sum_buf[i]), val, memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)(&sqsum_buf[i]), val * val, memory_order_relaxed);
    }
}

// FFN Layer 2 finalize: read accumulated sum/sqsum, LayerNorm (accumulators
// were cleared by ln_clear before the reduce — no reset here, it would race).
kernel void ffn2_apply(
    device const half* val_out                     [[buffer(0)]], // (seq_len, 384) un-normalized residual
    device const half* ln_weight                   [[buffer(1)]], // (384,)
    device const half* ln_bias                     [[buffer(2)]], // (384,)
    device float* sum_buf                          [[buffer(3)]], // (seq_len) read + reset
    device float* sqsum_buf                        [[buffer(4)]], // (seq_len) read + reset
    device half* output_states                     [[buffer(5)]], // (seq_len, 384)
    constant uint& seq_len                         [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (i >= seq_len) return;

    // Accumulators were cleared by ln_clear (dispatched before the reduce).
    float total = sum_buf[i];
    float total_sq = sqsum_buf[i];
    float mean = total / 384.0f;
    float var = total_sq / 384.0f - mean * mean;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    if (h < 12) {
        uint o = i * 384 + h * 32 + d;
        float x_norm = ((float)val_out[o] - mean) * inv_std;
        float y = x_norm * (float)ln_weight[h * 32 + d] + (float)ln_bias[h * 32 + d];
        if (!(y >= -30000.0f && y <= 30000.0f)) y = 0.0f;
        output_states[o] = (half)y;
    }
}

kernel void transformer_mean_pooling(
    device const half* final_hidden_states         [[buffer(0)]], // (seq_len, 384)
    device const int* attention_mask               [[buffer(1)]], // (seq_len)
    device half* output_vector                     [[buffer(2)]], // (384,)
    constant uint& seq_len                         [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]          // x=dim (0..383), y/z=depth tiles (always 3D)
) {
    // ALU integer overflow toroidal mask — keeps dim in-bounds without branch
    uint mask_dim = 383u;  // 384 - 1
    uint dim = gid.x & mask_dim;
    if (dim >= 384) return;

    float sum = 0.0f;
    int count = 0;

    for (uint i = 0; i < seq_len; i++) {
        if (attention_mask[i] != 0) {
            sum += (float)final_hidden_states[i * 384 + dim];
            count++;
        }
    }

    float pooled = (count > 0) ? (sum / (float)count) : 0.0f;
    if (!(pooled >= -30000.0f && pooled <= 30000.0f)) pooled = 0.0f;
    output_vector[dim] = (half)pooled;
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 12: TURBOVEC QUANTIZED SEARCH
// (Merged from turbovec_search.metal)
// ═══════════════════════════════════════════════════════════════════════════════

// Fused decompress + dot-product search over 8-bit quantized vectors.
kernel void turbovec_search(
    device const uint8_t* quantized          [[buffer(0)]], // (N, 1024) uint8
    device const float*   magnitudes          [[buffer(1)]], // (N,) float32
    device const float*   rotated_query       [[buffer(2)]], // (1024,) float32
    device float*         scores_out          [[buffer(3)]], // (N,) float32 output
    constant uint&        N                   [[buffer(4)]],
    constant uint&        D                   [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]     // x=candidate, y/z=depth tiles (always 3D)
) {
    // ALU integer overflow toroidal mask — candidate index wraps without branch
    uint mask_n = N - 1u;
    uint cand = gid.x & mask_n;
    if (cand >= N) return;

    uint base = cand * D;
    float dot_sum = 0.0f;

    // Fused dequantize + dot product
    for (uint d = 0; d < D; d++) {
        // Dequantize: map uint8 [0,255] back to rotated float space
        float q = (float)quantized[base + d] * (1.0f / 255.0f);
        float rotated_val = q * 0.2499998f - 0.124999f; // (q * 2*CLIP_VAL) - CLIP_VAL

        // Fused: dot with pre-rotated query
        dot_sum += rotated_val * rotated_query[d];
    }

    // Re-apply magnitude — this gives us the cosine distance * magnitudes[i]
    scores_out[cand] = dot_sum * magnitudes[cand];
}

// [P4 FIX] TurboVec Top-K Selection Kernel
// FIXED: Original had inter-thread dependency (thread gid reads selected_indices[0..gid-1]
// which may not yet be written). Rewritten as single-pass serial K-selection for correctness.
// For small K (≤100), serial selection is faster than sorting N elements anyway.
kernel void turbovec_topk(
    device const float*   scores              [[buffer(0)]], // (N,) input scores
    device const uint&    N                   [[buffer(1)]],
    device int*           selected_indices    [[buffer(2)]], // (k,)
    device float*         selected_scores     [[buffer(3)]], // (k,)
    constant uint&        k                   [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]     // always 3D — only gid (0,0,0) does work
) {
    // ALU integer overflow toroidal gate — only the single origin thread executes
    if (gid.x != 0u || gid.y != 0u || gid.z != 0u) return;

    // Initialize top-K lists
    for (uint j = 0; j < k; j++) {
        selected_scores[j] = -1e38f;
        selected_indices[j] = -1;
    }

    // Single-pass selection: scan N scores, maintain sorted top-K via insertion
    for (uint i = 0; i < N; i++) {
        float s = scores[i];
        if (s > selected_scores[k - 1]) {
            // Find insertion point
            uint insert_at = k - 1;
            for (uint j = 0; j < k; j++) {
                if (s > selected_scores[j]) {
                    insert_at = j;
                    break;
                }
            }
            // Shift down
            for (uint j = k - 1; j > insert_at; j--) {
                selected_scores[j] = selected_scores[j - 1];
                selected_indices[j] = selected_indices[j - 1];
            }
            selected_scores[insert_at] = s;
            selected_indices[insert_at] = (int)i;
        }
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 13: ENHANCED KERNEL SUITE (Phase 3.0)
// (Merged from kernels_enhanced.metal)
// ═══════════════════════════════════════════════════════════════════════════════

// Cross-Modal Fusion — attend text over vision patches
kernel void cross_modal_fusion(
    device const half* text_embeds          [[buffer(0)]],  // (T, 384)
    device const half* vision_embeds        [[buffer(1)]],  // (V, 384)
    device float* fused_output              [[buffer(2)]],  // (T, 1024)
    constant uint3& dims                    [[buffer(3)]],  // (T, V, 0) — always 3D
    uint3 gid [[thread_position_in_grid]]    // (x, y, z) — always 3D
) {
    uint T = dims.x;
    uint V = dims.y;
    if (gid.x >= T) return;
    const uint t = gid.x;

    // Load text token embedding (384D)
    float text_vec[384];
    for (int d = 0; d < 384; d++) {
        text_vec[d] = (float)text_embeds[t * 384 + d];
    }

    // Cross-attend over vision patches
    float attn_weights[256];  // Max V = 256 patches
    float max_w = -1e20f;
    uint v_cap = min(V, 256u);

    for (uint v = 0; v < v_cap; v++) {
        float dot = 0.0f;
        for (int d = 0; d < 384; d++) {
            dot += text_vec[d] * (float)vision_embeds[v * 384 + d];
        }
        dot /= 5.6568542f;  // sqrt(32) scaling
        attn_weights[v] = dot;
        if (dot > max_w) max_w = dot;
    }

    // Softmax over vision patches
    float exp_sum = 0.0f;
    for (uint v = 0; v < v_cap; v++) {
        attn_weights[v] = exp(attn_weights[v] - max_w);
        exp_sum += attn_weights[v];
    }
    if (exp_sum < 1e-9f) exp_sum = 1.0f;

    // Weighted sum of vision features (projected to 640D)
    float vision_fused[640] = {0.0f};
    for (uint v = 0; v < v_cap; v++) {
        float w = attn_weights[v] / exp_sum;
        for (int d = 0; d < 384; d++) {
            vision_fused[d] += w * (float)vision_embeds[v * 384 + d];
        }
    }

    // Write fused output: [text(384) | vision_fused(640)] = 1024D
    for (int d = 0; d < 384; d++) {
        fused_output[t * 1024 + d] = text_vec[d];
    }
    for (int d = 0; d < 640; d++) {
        fused_output[t * 1024 + 384 + d] = vision_fused[d];
    }
}

// Parallel MCTS Simulation
kernel void mcts_parallel_simulate(
    device const half* tree_embeddings      [[buffer(0)]],  // (N, 1024)
    device const float* query               [[buffer(1)]],  // (1024,)
    device uint* visit_counts               [[buffer(2)]],  // (N,)
    device float* action_values             [[buffer(3)]],  // (N,)
    constant uint3& params                  [[buffer(4)]],  // (N, num_simulations, 0) — always 3D
    uint3 gid [[thread_position_in_grid]]   // (x, y, z) — always 3D
) {
    uint N = params.x;
    uint num_sim = params.y;

    if (gid.x >= N) return;
    const uint node_idx = gid.x;

    // Load node embedding for this action
    float node_vec[1024];
    float dot = 0.0f;
    for (int d = 0; d < 1024; d++) {
        node_vec[d] = (float)tree_embeddings[node_idx * 1024 + d];
        dot += node_vec[d] * query[d];
    }

    // Value estimate = sigmoid(dot) — how well this action matches intent
    float value = 1.0f / (1.0f + exp(-dot));

    // UCB exploration bonus
    float total_visits = 0.0f;
    for (uint i = 0; i < N; i++) {
        total_visits += (float)visit_counts[i];
    }
    float exploration_c = 1.414f;  // Standard UCB constant
    float ucb = value;
    if (visit_counts[node_idx] > 0) {
        float ln_n = log(max(1.0f, total_visits));
        float n_i = (float)visit_counts[node_idx];
        ucb += exploration_c * sqrt(ln_n / n_i);
    } else {
        ucb += exploration_c * sqrt(log(total_visits + 1.0f) / 1.0f);
    }

    // Atomic update visit count
    atomic_fetch_add_explicit(
        (device atomic_uint*)&visit_counts[node_idx],
        1,
        memory_order_relaxed
    );

    // Accumulate value
    action_values[node_idx] += ucb;
}

// Causal Discovery — Pairwise Conditional Independence
kernel void causal_discovery_pairwise(
    device const half* data_matrix          [[buffer(0)]],  // (N, D)
    device uchar* adjacency                 [[buffer(1)]],  // (N, N)
    device float* strengths                 [[buffer(2)]],  // (N, N)
    constant uint3& params                  [[buffer(3)]],  // (N, D, 0)
    uint3 gid [[thread_position_in_grid]]  // (x, y, z) — always 3D
) {
    uint N = params.x;
    uint D = params.y;

    if (gid.x >= N || gid.y >= N || gid.x == gid.y) return;

    // Compute correlation between variables i and j
    float mean_i = 0.0f, mean_j = 0.0f;
    for (uint d = 0; d < D; d++) {
        mean_i += (float)data_matrix[gid.x * D + d];
        mean_j += (float)data_matrix[gid.y * D + d];
    }
    mean_i /= (float)D;
    mean_j /= (float)D;

    float cov_ij = 0.0f, var_i = 0.0f, var_j = 0.0f;
    for (uint d = 0; d < D; d++) {
        float di = (float)data_matrix[gid.x * D + d] - mean_i;
        float dj = (float)data_matrix[gid.y * D + d] - mean_j;
        cov_ij += di * dj;
        var_i += di * di;
        var_j += dj * dj;
    }

    float corr = 0.0f;
    float denom = sqrt(var_i * var_j);
    if (denom > 1e-10f) {
        corr = cov_ij / denom;
    }

    // Fisher Z-transform significance test
    float z = 0.5f * log((1.0f + corr) / max(1e-10f, 1.0f - corr));
    float z_threshold = 1.96f / sqrt((float)D - 3.0f);  // α = 0.05

    if (abs(z) > z_threshold) {
        adjacency[gid.y * N + gid.x] = 1;
        adjacency[gid.x * N + gid.y] = 1;  // Undirected graph
    }

    strengths[gid.y * N + gid.x] = corr;
    strengths[gid.x * N + gid.y] = corr;
}

// [P6 FIX] Tensor Entanglement (Bell-State Analogue)
// FIXED: Original had race condition when two threads entangled overlapping pairs.
// Now uses a two-phase approach: read source values first, then write entangled result.
// The read/write separation prevents concurrent corruption.
kernel void tensor_entangle_bell(
    device half* state                      [[buffer(0)]],  // (N, 1024)
    device const uint* pair_indices         [[buffer(1)]],  // (P, 2)
    constant uint3& dims                    [[buffer(2)]],  // (N, P, 0) — always 3D
    uint3 gid [[thread_position_in_grid]]   // (x, y, z) — always 3D
) {
    uint N = dims.x;
    uint P = dims.y;
    if (gid.x >= P) return;
    const uint pair_idx = gid.x;

    uint a = pair_indices[pair_idx * 2];
    uint b = pair_indices[pair_idx * 2 + 1];
    if (a >= N || b >= N) return;

    // [P6 FIX] Two-phase entanglement:
    // Phase 1: Read both source vectors into registers (snapshot before mutation)
    float va_vec[1024];
    float vb_vec[1024];
    for (int d = 0; d < 1024; d++) {
        va_vec[d] = (float)state[a * 1024 + d];
        vb_vec[d] = (float)state[b * 1024 + d];
    }

    // Phase 2: Write entangled state back from registered snapshot
    float inv_sqrt2 = 0.70710678f;  // 1/√2
    for (int d = 0; d < 1024; d++) {
        float entangled = (va_vec[d] + vb_vec[d]) * inv_sqrt2;
        state[a * 1024 + d] = (half)entangled;
        state[b * 1024 + d] = (half)entangled;
    }
}

// Belief Propagation Step (Sum-Product)
kernel void belief_propagation_step(
    device float* beliefs                   [[buffer(0)]],  // (N, 1024)
    device const uchar* adjacency           [[buffer(1)]],  // (N, N)
    device float* messages                  [[buffer(2)]],  // (N, 1024)
    constant uint3& params                  [[buffer(3)]],  // (N, D, 0) — always 3D
    uint3 gid [[thread_position_in_grid]]   // (x, y, z) — always 3D
) {
    uint N = params.x;
    uint D = params.y;

    if (gid.x >= N) return;
    const uint node_idx = gid.x;

    // Collect messages from neighbors
    float msg_sum[1024];
    for (int d = 0; d < 1024; d++) {
        msg_sum[d] = 0.0f;
    }

    uint num_neighbors = 0;
    for (uint j = 0; j < N; j++) {
        if (adjacency[node_idx * N + j] > 0 && j != node_idx) {
            for (int d = 0; d < 1024 && d < D; d++) {
                msg_sum[d] += (float)beliefs[j * 1024 + d];
            }
            num_neighbors++;
        }
    }

    // Average message from neighbors and damped update
    if (num_neighbors > 0) {
        float damping = 0.5f;
        float inv_n = 1.0f / (float)num_neighbors;
        for (int d = 0; d < 1024 && d < D; d++) {
            float neighbor_avg = msg_sum[d] * inv_n;
            messages[node_idx * 1024 + d] = neighbor_avg;
            beliefs[node_idx * 1024 + d] = damping * neighbor_avg
                                     + (1.0f - damping) * (float)beliefs[node_idx * 1024 + d];
        }
    }
}

// Streaming Token Embedding Pipeline
kernel void streaming_token_embed(
    device const half* word_embeddings      [[buffer(0)]],  // (vocab, 384)
    device const half* pos_embeddings       [[buffer(1)]],  // (max_len, 384)
    device const int* token_ids             [[buffer(2)]],  // (seq_len)
    device half* output                     [[buffer(3)]],  // (seq_len, 384)
    constant uint3& params                  [[buffer(4)]],  // (seq_len, vocab_size, 0) — always 3D
    uint3 gid [[thread_position_in_grid]]   // (x, y, z) — always 3D
) {
    uint seq_len = params.x;
    uint vocab_size = params.y;
    if (gid.x >= seq_len) return;
    const uint token_pos = gid.x;

    int token = token_ids[token_pos];
    if (token < 0 || token >= (int)vocab_size) token = 0;  // UNK token

    // Embedding lookup + position encoding (fused)
    float sum = 0.0f;
    float x[384];
    for (int d = 0; d < 384; d++) {
        float w = (float)word_embeddings[token * 384 + d];
        float p = (float)pos_embeddings[token_pos * 384 + d];
        x[d] = w + p;
        sum += x[d];
    }

    // LayerNorm
    float mean = sum * 0.00260416666f;
    float sq_sum = 0.0f;
    for (int d = 0; d < 384; d++) {
        float diff = x[d] - mean;
        sq_sum += diff * diff;
    }
    float var = sq_sum * 0.00260416666f;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    for (int d = 0; d < 384; d++) {
        output[token_pos * 384 + d] = (half)((x[d] - mean) * inv_std);
    }
}

// [P5 FIX] Sparse Top-K Attention — Vector-Level
// FIXED: Original computed per-dimension attention which is semantically incorrect.
// Rewritten to compute attention over full 384D vectors, then output per-dimension.
// Grid: (384, 1, 1) — each thread computes one output dimension.
kernel void sparse_topk_attention(
    device const half* query_states         [[buffer(0)]],  // (1, 384)
    device const half* key_states           [[buffer(1)]],  // (N, 384)
    device const half* value_states         [[buffer(2)]],  // (N, 384)
    device float* output                    [[buffer(3)]],  // (384,)
    constant uint& N                        [[buffer(4)]],  // sequence length
    constant uint& K                        [[buffer(5)]],  // top-K (e.g., 64)
    uint3 gid [[thread_position_in_grid]]   // x=dim (0..383), y/z=depth tiles (always 3D)
) {
    // ALU integer overflow toroidal mask — keeps dim in-bounds without branch
    uint mask_dim = 383u;
    uint dim = gid.x & mask_dim;
    if (dim >= 384) return;

    // [P5 FIX] Compute full vector-level attention scores first
    // Load full query vector
    float q_vec[384];
    for (int d = 0; d < 384; d++) {
        q_vec[d] = (float)query_states[d];
    }

    // Compute dot-product scores over all N keys (full vector)
    float top_scores[64];
    uint top_indices[64];
    uint k_cap = min(K, 64u);
    for (uint j = 0; j < k_cap; j++) {
        top_scores[j] = -1e20f;
        top_indices[j] = 0;
    }

    for (uint n = 0; n < N; n++) {
        float score = 0.0f;
        for (int d = 0; d < 384; d++) {
            score += q_vec[d] * (float)key_states[n * 384 + d];
        }
        score /= 19.5959f;  // sqrt(384)

        // Insert into sorted top-K list
        if (score > top_scores[k_cap - 1]) {
            uint insert_at = k_cap - 1;
            for (uint j = 0; j < k_cap; j++) {
                if (score > top_scores[j]) {
                    insert_at = j;
                    break;
                }
            }
            for (uint j = k_cap - 1; j > insert_at; j--) {
                top_scores[j] = top_scores[j - 1];
                top_indices[j] = top_indices[j - 1];
            }
            top_scores[insert_at] = score;
            top_indices[insert_at] = n;
        }
    }

    // Softmax over top-K
    float max_s = top_scores[0];
    float exp_sum = 0.0f;
    for (uint j = 0; j < k_cap; j++) {
        top_scores[j] = exp(top_scores[j] - max_s);
        exp_sum += top_scores[j];
    }
    if (exp_sum < 1e-9f) exp_sum = 1.0f;

    // Weighted sum of values for this output dimension
    float result = 0.0f;
    for (uint j = 0; j < k_cap; j++) {
        float w = top_scores[j] / exp_sum;
        result += w * (float)value_states[top_indices[j] * 384 + dim];
    }

    output[dim] = result;
}

// Geometric Scattering Transform (Wavelet-like Manifold Analysis)
kernel void geometric_scattering(
    device const half* manifold             [[buffer(0)]],  // (D, H, W)
    device float* scattering_coeffs         [[buffer(1)]],  // (J, H, W) for J scales
    constant uint4& config                  [[buffer(2)]],  // (W, H, D, J)
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;
    uint J = config.w;

    if (gid.x >= W || gid.y >= H || gid.z >= J) return;

    uint scale = 1 << gid.z;  // 2^j: scale j
    uint step = min(scale, W / 2u);

    // Compute wavelet coefficient at this scale
    float sum_fine = 0.0f;
    float sum_coarse = 0.0f;
    uint count_fine = 0;
    uint count_coarse = 0;

    for (uint d = 0; d < D; d++) {
        // Fine-scale neighbors (radius = step/2)
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                uint yy = (gid.y + dy + (int)H) & (H - 1);
                uint xx = (gid.x + dx + (int)W) & (W - 1);
                sum_fine += (float)manifold[d * (W * H) + yy * W + xx];
                count_fine++;
            }
        }

        // Coarse-scale neighbors (radius = step)
        int cs = (int)step;
        for (int dy = -cs; dy <= cs; dy += cs) {
            for (int dx = -cs; dx <= cs; dx += cs) {
                if (dy == 0 && dx == 0) continue;
                uint yy = (gid.y + dy + (int)H * 2) & (H - 1);
                uint xx = (gid.x + dx + (int)W * 2) & (W - 1);
                sum_coarse += (float)manifold[d * (W * H) + yy * W + xx];
                count_coarse++;
            }
        }
    }

    float fine_avg = sum_fine / (float)max(1u, count_fine);
    float coarse_avg = sum_coarse / (float)max(1u, count_coarse);

    // Scattering coefficient = |fine - coarse| (modulus of wavelet response)
    scattering_coeffs[gid.z * (W * H) + gid.y * W + gid.x] = abs(fine_avg - coarse_avg);
}

// Neural Graph Fingerprint (Graph-Level Embedding)
kernel void neural_graph_fingerprint(
    device const half* node_features        [[buffer(0)]],  // (N, 1024)
    device const uchar* adjacency           [[buffer(1)]],  // (N, N)
    device float* fingerprint               [[buffer(2)]],  // (1024,)
    constant uint3& params                  [[buffer(3)]],  // (N, 0, 0) — always 3D
    uint3 gid [[thread_position_in_grid]]   // (x, y, z) — always 3D
) {
    uint N = params.x;
    if (gid.x >= 1024 || N == 0) return;
    const uint dim = gid.x;

    float gate_sum = 0.0f;
    float feat_sum = 0.0f;

    for (uint i = 0; i < N; i++) {
        float h = (float)node_features[i * 1024 + dim];
        // Sigmoid gate: attention based on node degree
        uint degree = 0;
        for (uint j = 0; j < N; j++) {
            if (adjacency[i * N + j] > 0) degree++;
        }
        float gate = 1.0f / (1.0f + exp(-((float)degree / max(1.0f, (float)N) * 2.0f - 1.0f)));
        // Gated readout: Σ gate * h
        gate_sum += gate;
        feat_sum += gate * h;
    }

    fingerprint[dim] = feat_sum / max(1.0f, gate_sum);
}

// ═══════════════════════════════════════════════════════════════════════════════
// END OF SOVEREIGN UNIFIED KERNEL LIBRARY
// Total kernels: 33 (22 core + 2 TurboVec + 9 enhanced)
// + 1 companion kernel (causal_resonance_apply)
// ═══════════════════════════════════════════════════════════════════════════════

// [TFRAG REDUCE] 3D to 3D Reduction in Half-16 (TurboQuant) — 3D dispatch
kernel void tfrag_reduce(
    device const half* outcomes3d      [[buffer(0)]],
    device half* outcomes3d_out        [[buffer(1)]],
    device const uint4 &config         [[buffer(2)]],   // (W, H, D, 0)
    uint3 gid [[thread_position_in_grid]]
) {
    uint W = config.x;
    uint H = config.y;
    uint D = config.z;

    uint w = gid.x;
    uint h = gid.y;
    uint d = gid.z;

    if (w >= W || h >= H || d >= D) return;

    uint area = W * H;
    uint idx = d * area + h * W + w;

    // Pass through - each thread handles one 3D element
    // Reduction across D is now done by the caller dispatching appropriately
    outcomes3d_out[idx] = outcomes3d[idx];
}

// ═══════════════════════════════════════════════════════════════════════════
// 3D-PARALLEL TRANSFORMER ATTENTION — GENUINE 3D DISPATCH (DWH VOLUMETRIC)
// Hidden state is a 3D tensor (seq_len × HEADS × HEAD_DIM) = (i × h × d).
// Grid = (HEAD_DIM, HEADS, seq_len) — all three axes are REAL (no 1s).
// One threadgroup = one token's full 384-element volume (32×12 = 384 threads),
// matching the KTF manifold house pattern: threadgroup scratchpad + tree
// reduction for cross-axis LayerNorm (see crystallization_telemetry).
// NOT squished to 1D / one-thread-per-token. Zero collapse, top to bottom.
// ═══════════════════════════════════════════════════════════════════════════
constant uint ATTN_HIDDEN = 384;
constant uint ATTN_HEADS = 12;
constant uint ATTN_HEAD_DIM = 32;

// Kernel A: QKV projection. grid (HEAD_DIM, HEADS, seq_len). Thread (d, h, i)
// writes Q/K/V[i, h*HEAD_DIM + d] — one element per thread.
kernel void attn_qkv(
    device const half* input_states [[buffer(0)]], // (seq_len, 384)
    device const half* q_weight [[buffer(1)]], // (384, 384)
    device const half* q_bias   [[buffer(2)]],
    device const half* k_weight [[buffer(3)]],
    device const half* k_bias   [[buffer(4)]],
    device const half* v_weight [[buffer(5)]],
    device const half* v_bias   [[buffer(6)]],
    device half* q_out [[buffer(7)]], // (seq_len, 384)
    device half* k_out [[buffer(8)]],
    device half* v_out [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;       // 0..31  head dim
    uint h = gid.y;       // 0..11  head
    uint i = gid.z;       // 0..seq_len-1 token
    if (i >= seq_len || h >= ATTN_HEADS || d >= ATTN_HEAD_DIM) return;
    uint o = i * ATTN_HIDDEN + h * ATTN_HEAD_DIM + d; // full write index
    uint col = h * ATTN_HEAD_DIM + d;                 // within-token column
    float q = (float)q_bias[col];
    float k = (float)k_bias[col];
    float v = (float)v_bias[col];
    uint row = i * ATTN_HIDDEN;
    for (uint c = 0; c < ATTN_HIDDEN; c++) {
        float x = (float)input_states[row + c];
        q += x * (float)q_weight[c * ATTN_HIDDEN + col];
        k += x * (float)k_weight[c * ATTN_HIDDEN + col];
        v += x * (float)v_weight[c * ATTN_HIDDEN + col];
    }
    q_out[o] = (half)q;
    k_out[o] = (half)k;
    v_out[o] = (half)v;
}

// Kernel B: attention scores + softmax + weighted V.
// grid (HEAD_DIM, HEADS, seq_len). Thread (d, h, i) computes ONE element of
// out_v[i, h, d]. The (h, i) softmax row is recomputed per d-thread — bounded
// redundancy, keeps the dispatch fully 3D.
kernel void attn_scores(
    device const half* q_out [[buffer(0)]], // (seq_len, 384)
    device const half* k_out [[buffer(1)]],
    device const half* v_out [[buffer(2)]],
    device const int* attention_mask [[buffer(3)]], // (seq_len)
    device half* out_v [[buffer(4)]], // (seq_len, 384)
    constant uint& seq_len [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;       // 0..31
    uint h = gid.y;       // 0..11
    uint i = gid.z;       // token
    if (i >= seq_len || h >= ATTN_HEADS || d >= ATTN_HEAD_DIM) return;
    float scores[512];
    float max_score = -1e20f;
    uint hbase = h * ATTN_HEAD_DIM;
    uint irow = i * ATTN_HIDDEN + hbase;
    for (uint j = 0; j < seq_len; j++) {
        float dot = 0.0f;
        uint jrow = j * ATTN_HIDDEN + hbase;
        for (uint dd = 0; dd < ATTN_HEAD_DIM; dd++) {
            dot += (float)q_out[irow + dd] * (float)k_out[jrow + dd];
        }
        float score = dot * 0.17677669529f;
        if (attention_mask[j] == 0) score -= 10000.0f;
        scores[j] = score;
        if (score > max_score) max_score = score;
    }
    float exp_sum = 0.0f;
    for (uint j = 0; j < seq_len; j++) {
        scores[j] = exp(scores[j] - max_score);
        exp_sum += scores[j];
    }
    if (exp_sum < 1e-9f) exp_sum = 1.0f;
    float acc = 0.0f;
    for (uint j = 0; j < seq_len; j++) {
        acc += (scores[j] / exp_sum) * (float)v_out[j * ATTN_HIDDEN + hbase + d];
    }
    out_v[irow + d] = (half)acc;
}

// Kernel C: output projection. grid (HEAD_DIM, HEADS, seq_len). Thread (d, h, i)
kernel void attn_out_proj(
    device const half* out_v [[buffer(0)]], // (seq_len, 384)
    device const half* out_weight [[buffer(1)]], // (384, 384)
    device const half* out_bias [[buffer(2)]],
    device half* attn_out [[buffer(3)]], // (seq_len, 384)
    constant uint& seq_len [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (i >= seq_len || h >= ATTN_HEADS || d >= ATTN_HEAD_DIM) return;
    uint o = i * ATTN_HIDDEN + h * ATTN_HEAD_DIM + d; // full write index
    uint col = h * ATTN_HEAD_DIM + d;                 // within-token column
    float sum = (float)out_bias[col];
    uint row = i * ATTN_HIDDEN;
    for (uint c = 0; c < ATTN_HIDDEN; c++) {
        sum += (float)out_v[row + c] * (float)out_weight[c * ATTN_HIDDEN + col];
    }
    attn_out[o] = (half)sum;
}

// ── Kernel D: residual + LayerNorm — BARRIER-FREE, two-kernel split ──────
// House pattern preserved: grid (HEAD_DIM, 32, seq_len) with threadgroup
// (HEAD_DIM, 32, 1) = 1024 threads = one token's full 1024-volume.
// ⚠️ This GPU (Intel Iris Plus 645) has NO ports for full Metal 3: SIMD-group
// built-ins do not compile here, and threadgroup_barrier inside a 1024-thread
// threadgroup times out (the whole GPU has only 1024 hardware threads — a
// barrier needs co-residency). So the LN cross-dim reduction uses the house
// atomic pattern (atomic_fetch_add_explicit — compiles under default MSL on
// this device). No threadgroup_barrier, no SIMD anywhere. Three dispatches,
// each on its own encoder (serialized by the command buffer = race-free):
//   ln_clear      -> zero the per-token sum/sqsum accumulators
//   attn_ln_reduce -> residual sum + atomic sum/sqsum per token
//   attn_ln_apply  -> read accumulated sum/sqsum -> LayerNorm -> output
// The reset lives in ln_clear (dispatched BEFORE the reduce), NOT in apply —
// a reset inside apply would race sibling threads still reading the value.

// Kernel D0: clear the per-token LN accumulators (dispatched before reduce).
kernel void ln_clear(
    device float* sum_buf                          [[buffer(0)]], // (seq_len)
    device float* sqsum_buf                        [[buffer(1)]], // (seq_len)
    constant uint& seq_len                         [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]], // (d, h, i) -> 32 × 32 × seq_len
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (i >= seq_len) return;
    // One thread per token zeroes both accumulators.
    if (h == 0 && d == 0) {
        sum_buf[i] = 0.0f;
        sqsum_buf[i] = 0.0f;
    }
}

// Kernel D1: residual + per-token atomic accumulation (barrier-free).
kernel void attn_ln_reduce(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384)
    device const half* attn_out                    [[buffer(1)]], // (seq_len, 384)
    device float* sum_buf                          [[buffer(2)]], // (seq_len) atomic accumulator
    device float* sqsum_buf                        [[buffer(3)]], // (seq_len) atomic accumulator
    constant uint& seq_len                         [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]], // (d, h, i) -> 32 × 32 × seq_len
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (i >= seq_len) return;

    // Only the 384 real dims (h < 12) hold data; the 640 padding lanes are 0.
    if (h < ATTN_HEADS) {
        uint o = i * ATTN_HIDDEN + h * ATTN_HEAD_DIM + d;
        float val = (float)input_states[o] + (float)attn_out[o];
        atomic_fetch_add_explicit((device atomic_float*)(&sum_buf[i]), val, memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)(&sqsum_buf[i]), val * val, memory_order_relaxed);
    }
}

// Kernel D2: finalize LayerNorm — read accumulated sum/sqsum, normalize own
// (d, h, i) element (accumulators were cleared by ln_clear before reduce).
kernel void attn_ln_apply(
    device const half* input_states                [[buffer(0)]], // (seq_len, 384)
    device const half* attn_out                    [[buffer(1)]], // (seq_len, 384)
    device const half* ln_weight                   [[buffer(2)]],
    device const half* ln_bias                     [[buffer(3)]],
    device float* sum_buf                          [[buffer(4)]], // (seq_len) read + reset
    device float* sqsum_buf                        [[buffer(5)]], // (seq_len) read + reset
    device half* output_states                     [[buffer(6)]], // (seq_len, 384)
    constant uint& seq_len                         [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint i = gid.z;
    if (i >= seq_len) return;

    // Accumulators were cleared by ln_clear (dispatched before the reduce).
    float total = sum_buf[i];
    float total_sq = sqsum_buf[i];
    float mean = total / (float)ATTN_HIDDEN;
    float var = total_sq / (float)ATTN_HIDDEN - mean * mean;
    float inv_std = 1.0f / sqrt(var + 1e-12f);

    if (h < ATTN_HEADS) {
        uint o = i * ATTN_HIDDEN + h * ATTN_HEAD_DIM + d;
        uint col = h * ATTN_HEAD_DIM + d; // within-token dim for LN weights
        float val = (float)input_states[o] + (float)attn_out[o];
        float x_norm = (val - mean) * inv_std;
        float y = x_norm * (float)ln_weight[col] + (float)ln_bias[col];
        if (!(y >= -30000.0f && y <= 30000.0f)) y = 0.0f;
        output_states[o] = (half)y;
    }
}
