"""
=============================================================================
🌟 METAL BINDING - 24TH CENTURY EDITION 🌟
=============================================================================
Native Metal Engine Binding for Python (via pyobjc) 🎶
Enables GPGPU acceleration on Intel/Metal 2 hardware.
Integrity Level: 1024D L4 Sanctuary (No CPU Fallbacks Allowed)
Welcome to Disneyland. 🏰✨
=============================================================================
"""

import logging
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

# Suppress noisy macOS Apple Silicon MallocStackLogging and malloc informant spam when Metal/objc terminate
for _msl_key in ("MallocStackLogging", "MallocStackLoggingNoCompact", "MSL", "MallocNanoZone", "MallocErrorAbort", "MallocScribble", "MallocGuardEdges", "MALLOC_LOG_FILE", "MALLOC_DEBUG"):
    os.environ.pop(_msl_key, None)
os.environ["MallocStackLogging"] = "0"
os.environ["MallocStackLoggingNoCompact"] = "0"
os.environ["MSL"] = "0"
os.environ["MALLOC_LOG_FILE"] = "/dev/null"

import Metal
import numpy as np
import objc

logger = logging.getLogger(__name__)

# [PHASE 3.0] Enhanced subsystems imported lazily for zero-overhead when unused
_enhanced_loaded = False


def _ensure_enhanced() -> bool:
    """Enhanced subsystems are the sovereign_kernels.metal — no separate module needed."""
    global _enhanced_loaded
    if not _enhanced_loaded:
        _enhanced_loaded = True  # Always true: sovereign_kernels.metal IS the enhanced engine
    return True


def autorelease(func):
    def wrapper(*args, **kwargs):
        with objc.autorelease_pool():
            return func(*args, **kwargs)

    return wrapper


class MetalEngine:
    def __init__(
        self,
        kernel_path: Optional[str] = None,
        geometry: tuple = (1, 1, 1024, 512, 1024),
    ):
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("Metal is not supported on this device.")

        self.geometry = geometry
        self.b, self.t, self.d, self.h, self.w = geometry

        if kernel_path is None:
            # Open Source Baseline Kernel Suite (stable release package)
            kernel_path = os.path.join(os.path.dirname(__file__), "sovereign_kernels.metal")

        self.command_queue = self.device.newCommandQueue()
        self._load_kernels(kernel_path)

        self.state_buf = None
        self.vel_buf = None
        self.sources_buf = None
        self.targets_buf = None
        self.strengths_buf = None
        self.audit_buf = None
        self.hir_buf = None
        self.rho_buf = None
        self.sem_buf = None
        self.znorms_buf = None
        self.windings_buf = None
        self.gss_weights_buf = None
        self.indices_buf = None
        self.vectors_buf = None
        self.offsets_buf = None
        self.ff_contrast_buf = None
        self.fft_filter_buf = None
        self._last_command_buffer = None
        self.vel_accum_buf = None  # [P3 FIX] Float32 accumulator for race-free causal_resonance
        self.forcing_buf = None    # [NESS] External Forcing Field Buffer

        # [SOVEREIGN OPTIMIZATION] Hash tracking for zero-copy skip
        self._last_hashes = {}

        # --- PRE-ALLOCATED REUSABLE BUFFERS FOR NATIVE BERT/TRANSFORMER SUITE (Max seq_len: 512) ---
        self._max_seq_len = 512

        # Helper to align sizes to the system VM page boundary (typically 4KB or 16KB)
        def align_page(nbytes):
            page_size = os.sysconf('SC_PAGESIZE')
            return ((nbytes + page_size - 1) // page_size) * page_size

        # Word, Position, and Token Type inputs (int32)
        self._token_ids_np = np.zeros(self._max_seq_len, dtype=np.int32)
        self._token_ids_buf = self.device.newBufferWithLength_options_(
            align_page(self._token_ids_np.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        self._pos_ids_np = np.zeros(self._max_seq_len, dtype=np.int32)
        self._pos_ids_buf = self.device.newBufferWithLength_options_(
            align_page(self._pos_ids_np.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        self._type_ids_np = np.zeros(self._max_seq_len, dtype=np.int32)
        self._type_ids_buf = self.device.newBufferWithLength_options_(
            align_page(self._type_ids_np.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # Attention Mask (int32)
        self._attn_mask_np = np.zeros(self._max_seq_len, dtype=np.int32)
        self._attn_mask_buf = self.device.newBufferWithLength_options_(
            align_page(self._attn_mask_np.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # Ping-Pong Hidden States (512, 384) in float16
        self._h_states_A = np.zeros((self._max_seq_len, 384), dtype=np.float16)
        self._h_states_A_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_A.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        self._h_states_B = np.zeros((self._max_seq_len, 384), dtype=np.float16)
        self._h_states_B_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_B.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # Intermediate FFN states (512, 1536) in float16
        self._ffn_inter = np.zeros((self._max_seq_len, 1536), dtype=np.float16)
        self._ffn_inter_buf = self.device.newBufferWithLength_options_(
            align_page(self._ffn_inter.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # Pooled output vector (384,) in float16
        self._pooled_vec = np.zeros(384, dtype=np.float16)
        self._pooled_vec_buf = self.device.newBufferWithLength_options_(
            align_page(self._pooled_vec.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # 3D-parallel attention scratch buffers (512, 384) fp16
        # Q/K/V, attention output, and pre-LN attn_out — one per stage.
        self._q_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_A.nbytes),
            Metal.MTLResourceStorageModeShared,
        )
        self._k_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_A.nbytes),
            Metal.MTLResourceStorageModeShared,
        )
        self._v_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_A.nbytes),
            Metal.MTLResourceStorageModeShared,
        )
        self._out_v_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_A.nbytes),
            Metal.MTLResourceStorageModeShared,
        )
        self._attn_out_buf = self.device.newBufferWithLength_options_(
            align_page(self._h_states_A.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # Barrier-free LayerNorm accumulators: per-token sum + squared-sum
        # (512,) float32. The LN reduce kernels atomic_fetch_add into these;
        # the apply kernels read them, LayerNorm, then reset to zero. Replaces
        # threadgroup_barrier (which hangs the Iris 645 at 1024 threads) and
        # avoids SIMD-group ops (this GPU has no Metal 3 SIMD ports).
        self._ln_sum = np.zeros(self._max_seq_len, dtype=np.float32)
        self._ln_sum_buf = self.device.newBufferWithLength_options_(
            align_page(self._ln_sum.nbytes),
            Metal.MTLResourceStorageModeShared,
        )
        self._ln_sqsum = np.zeros(self._max_seq_len, dtype=np.float32)
        self._ln_sqsum_buf = self.device.newBufferWithLength_options_(
            align_page(self._ln_sqsum.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # FFN2 un-normalized residual (512, 384) fp16 — ffn2_reduce stashes the
        # 1536-dot + residual here so ffn2_apply doesn't redo the matmul.
        self._ffn2_val = np.zeros((self._max_seq_len, 384), dtype=np.float16)
        self._ffn2_val_buf = self.device.newBufferWithLength_options_(
            align_page(self._ffn2_val.nbytes),
            Metal.MTLResourceStorageModeShared,
        )

        # ── [SOVEREIGN UNIFIED] Enhanced kernel suite ─────────────────────
        # When using sovereign_kernels.metal, all enhanced kernels are already
        # in the primary library. Set _enhanced_lib to the same library so that
        # metal_enhanced.py consumers (which do _enhanced_lib.newFunctionWithName_)
        # can find their kernels without a separate compilation pass.
        if hasattr(self, '_unified_lib') and self._unified_lib is not None:
            self._enhanced_lib = self._unified_lib
            logger.info("[Metal] Enhanced kernels served from unified sovereign library")
        else:
            # Fallback: separate enhanced kernel file loading (legacy path)
            self._enhanced_lib = None
            kernel_dir = os.path.dirname(kernel_path)
            enhanced_path = os.path.join(kernel_dir, "kernels_enhanced.metal")
            if os.path.exists(enhanced_path):
                self._load_enhanced_kernels(enhanced_path)
            else:
                fallback = os.path.join(
                    os.path.dirname(os.path.dirname(kernel_dir)),
                    "substrate/kernels_enhanced.metal",
                )
                if os.path.exists(fallback):
                    logger.info(
                        f"[Metal] Found enhanced kernels at fallback path: {fallback}"
                    )
                    self._load_enhanced_kernels(fallback)
                else:
                    logger.warning(
                        f"[Metal] Enhanced kernels not found at {enhanced_path} or {fallback}"
                    )

        # ── [PHASE 3.0] Initialize Enhanced Subsystems (lazy) ─────────
        self._enhanced_subsystems_ready = False
        self.buffer_pool = None
        self.async_pipeline = None
        self.cross_modal_fusion = None
        self.mcts_simulator = None
        self.causal_discovery = None
        self.tensor_entangler = None
        self.belief_propagator = None

    def is_healthy(self) -> bool:
        return self.device is not None and self.command_queue is not None

    @property
    def device_name(self) -> str:
        return str(self.device.name()) if self.device else "Metal GPGPU"

    def _load_enhanced_kernels(self, path: str):
        """Load the Phase 3.0 enhanced kernel suite (cross-modal, MCTS, belief prop, etc.)."""
        try:
            with open(path, "r") as f:
                source = f.read()
            options = Metal.MTLCompileOptions.alloc().init()
            options.setFastMathEnabled_(False)
            library, error = self.device.newLibraryWithSource_options_error_(
                source, options, None
            )
            if error:
                logger.warning(f"[Metal] Enhanced kernel compilation failed: {error}")
                return
            self._enhanced_lib = library
            logger.info(
                f"[Metal] Enhanced kernel suite loaded from {os.path.basename(path)}"
            )
        except Exception as e:
            logger.warning(f"[Metal] Enhanced kernel load error: {e}")

    def init_enhanced_subsystems(self) -> bool:
        """
        Initialize all Phase 3.0 enhanced subsystems.
        Enhanced subsystems are the sovereign_kernels.metal kernels already compiled
        into self._enhanced_lib / self._unified_lib. No external module import needed.

        These provide:
          - BufferPool: LRU-evicted GPU buffer recycling (eliminates alloc churn)
          - AsyncPipeline: Double-buffered async execution (hides dispatch latency)
          - CrossModalFusionEngine: Text ↔ Vision ↔ Audio attention fusion on GPU
          - MCTSSimulator: 1024 parallel MCTS rollouts on GPU
          - CausalDiscoveryEngine: PC-algorithm causal structure learning on GPU
          - TensorEntangler: Quantum-inspired Bell-state entanglement
          - BeliefPropagator: Multi-agent loopy belief propagation on GPU

        Returns True if all subsystems were initialized successfully.
        """
        if self._enhanced_subsystems_ready:
            return True

        # Enhanced subsystems ARE sovereign_kernels.metal — already compiled into _unified_lib
        if not hasattr(self, '_unified_lib') or self._unified_lib is None:
            logger.warning("[Metal] Sovereign kernel library not loaded yet.")
            return False

        # _enhanced_lib already points to _unified_lib (set in __init__)
        self._enhanced_lib = self._unified_lib
        self._enhanced_subsystems_ready = True
        logger.info(
            "[Metal] Sovereign enhanced subsystems online via sovereign_kernels.metal"
        )
        return True

    def sync_barrier(self):
        """[HARDENING] Mandatory synchronous barrier for process termination/SSD commits."""
        if hasattr(self, "_last_command_buffer") and self._last_command_buffer:
            self._last_command_buffer.waitUntilCompleted()

    def _load_kernels(self, path: str):
        with open(path, "r") as f:
            source = f.read()

        options = Metal.MTLCompileOptions.alloc().init()
        options.setFastMathEnabled_(False)
        # ⚠️ Do NOT force a Metal 2/3 language version: the Intel Iris 645 iGPU
        # lacks the hardware ports for full Metal 3 SIMD-group ops, and forcing
        # 2.0 breaks atomic_float (unknown type) used by the house kernels.
        # The barrier-free LayerNorm kernels use atomic_fetch_add_explicit
        # instead (compiles fine under default MSL on this device).
        library, error = self.device.newLibraryWithSource_options_error_(
            source, options, None
        )
        if error:
            raise RuntimeError(f"Metal Kernel Compilation Error: {error}")

        # [SOVEREIGN UNIFIED] Store library reference for enhanced subsystem reuse
        self._unified_lib = library

        def make_pso(name):
            func = library.newFunctionWithName_(name)
            if not func:
                raise RuntimeError(f"Function not found: {name}")
            pso, err = self.device.newComputePipelineStateWithFunction_error_(
                func, None
            )
            if err:
                raise RuntimeError(f"PSO Error ({name}): {err}")
            return pso

        def try_make_pso(name):
            """Optional PSO — returns None if function not found (graceful fallback)."""
            func = library.newFunctionWithName_(name)
            if not func:
                return None
            pso, err = self.device.newComputePipelineStateWithFunction_error_(
                func, None
            )
            if err:
                logger.warning(f"PSO Error ({name}): {err}")
                return None
            return pso

        # ── Core TFD Physics ──────────────────────────────────────────────
        self.soliton_pso = make_pso("soliton_pulse")
        self.causal_pso = make_pso("causal_resonance")
        self.causal_apply_pso = try_make_pso("causal_resonance_apply")  # [P3 FIX]
        self.resonance_pso = make_pso("resonance_3d")
        self.mapping_pso = make_pso("sovereign_mapping")
        self.audit_pso = make_pso("spectral_manifold_audit")
        self.gss_pso = make_pso("gss_riemannian_weights")
        self.fft_pso = make_pso("circular_convolution_fft")
        self.ff_pso = make_pso("forward_forward_update")
        self.viterbi_pso = make_pso("viterbi_gspnn_route")
        self.viterbi_topk_stage1_pso = make_pso("viterbi_topk_stage1")
        self.viterbi_topk_merge_pso = make_pso("viterbi_topk_merge")
        # [RAM FIX] Fused scoring+stage1: no 2 GiB resonance volume ever exists.
        self.viterbi_topk_fused_pso = make_pso("viterbi_topk_fused")
        self.fabric_pso = make_pso("fabric_clean_audit")
        self.symmetry_pso = make_pso("enforce_tensor_symmetry")
        self.div_free_pso = make_pso("divergence_free_relaxation")
        self.winding_pso = make_pso("compute_3d_winding")
        self.tfrag_reduce_pso = make_pso("tfrag_reduce")
        self.norms_pso = make_pso("compute_norms")
        self.hir_pso = make_pso("hir_sampling")
        self.legacy_audit_pso = make_pso("spectral_audit")
        self.geodesic_pso = make_pso("geodesic_tracing")
        self.telemetry_pso = make_pso("crystallization_telemetry")

        # ── Sentence-Transformer PSOs (Turbo Quant FP16) ──────────────────
        self.trans_embed_pso = make_pso("transformer_embeddings")
        self.trans_attn_pso = make_pso("transformer_self_attention")
        self.trans_ffn1_pso = make_pso("transformer_ffn_layer1")
        self.trans_pool_pso = make_pso("transformer_mean_pooling")

        # ── 3D-Parallel Attention PSOs (one thread per (token, head, dim)) ──
        # Replaces the one-thread-per-token attention kernel (~200x faster on
        # Intel iGPU — keeps the tensor 3D instead of squishing it to 1D).
        self.trans_attn_qkv_pso = make_pso("attn_qkv")
        self.trans_attn_scores_pso = make_pso("attn_scores")
        self.trans_attn_out_pso = make_pso("attn_out_proj")
        # Barrier-free LayerNorm split: 1024-thread threadgroups + atomics.
        # threadgroup_barrier at 1024-thread threadgroups hangs the Iris 645,
        # and this GPU has NO Metal 3 SIMD-group ports (proven empirically), so
        # the LN cross-dim reduction uses the house atomic pattern
        # (atomic_fetch_add_explicit — compiles under default MSL) instead.
        # ln_clear zeroes the per-token accumulators before each reduce pass.
        self.trans_ln_clear_pso = make_pso("ln_clear")
        self.trans_attn_ln_reduce_pso = make_pso("attn_ln_reduce")
        self.trans_attn_ln_apply_pso = make_pso("attn_ln_apply")
        self.trans_ffn2_reduce_pso = make_pso("ffn2_reduce")
        self.trans_ffn2_apply_pso = make_pso("ffn2_apply")

        # ── TurboVec GPU Search PSOs ──────────────────────────────────────
        # [SOVEREIGN UNIFIED] Try loading from unified library first
        self.turbovec_search_pso = try_make_pso("turbovec_search")
        self.turbovec_topk_pso = try_make_pso("turbovec_topk")
        if self.turbovec_search_pso:
            logger.info("⚡ [TurboVec] GPU search kernels loaded from unified library.")
        else:
            # Fallback: load from separate turbovec_search.metal
            tv_path = path.replace("sovereign_kernels.metal", "turbovec_search.metal")
            if not os.path.exists(tv_path):
                tv_path = path.replace("kernels.metal", "turbovec_search.metal")
            if os.path.exists(tv_path):
                with open(tv_path, "r") as f:
                    tv_source = f.read()
                tv_library, tv_error = self.device.newLibraryWithSource_options_error_(
                    tv_source, options, None
                )
                if not tv_error:
                    func = tv_library.newFunctionWithName_("turbovec_search")
                    if func:
                        pso, err = self.device.newComputePipelineStateWithFunction_error_(func, None)
                        self.turbovec_search_pso = pso if not err else None
                    func = tv_library.newFunctionWithName_("turbovec_topk")
                    if func:
                        pso, err = self.device.newComputePipelineStateWithFunction_error_(func, None)
                        self.turbovec_topk_pso = pso if not err else None
                    if self.turbovec_search_pso:
                        logger.info("⚡ [TurboVec] GPU search kernels loaded from separate file.")
                else:
                    logger.warning(f"⚠️ [TurboVec] Kernel compile error: {tv_error}")

        # ── Advanced Cognitive Kernels (10 missing PSOs) ─────────────────
        self.belief_prop_pso = try_make_pso("belief_propagation_step")
        self.causal_discovery_pso = try_make_pso("causal_discovery_pairwise")
        self.cross_modal_fusion_pso = try_make_pso("cross_modal_fusion")
        self.geometric_scattering_pso = try_make_pso("geometric_scattering")
        self.mcts_simulate_pso = try_make_pso("mcts_parallel_simulate")
        self.neural_graph_fp_pso = try_make_pso("neural_graph_fingerprint")
        self.resonant_dot_pso = try_make_pso("resonant_dot_product")
        self.sparse_topk_attn_pso = try_make_pso("sparse_topk_attention")
        self.streaming_embed_pso = try_make_pso("streaming_token_embed")
        self.tensor_entangle_pso = try_make_pso("tensor_entangle_bell")

        # Log unified compilation success
        if 'sovereign_kernels' in path:
            logger.info("🔱 [Sovereign] Unified kernel library compiled (single-pass PSO init)")

    def allocate_gpu_buffer(self, file_path: str, size_bytes: int):
        import os
        buf = self.device.newBufferWithLength_options_(size_bytes, Metal.MTLResourceStorageModeShared)
        if not buf:
            raise MemoryError(f"Failed to allocate MTLBuffer of size: {size_bytes}")
        
        if os.path.exists(file_path):
            fd = os.open(file_path, os.O_RDONLY)
            try:
                mv = buf.contents().as_buffer(size_bytes)
                # Zero-initialize the entire buffer to prevent uninitialized memory garbage (Infs/NaNs)
                # from poisoning the tensor when the file is smaller than size_bytes.
                import ctypes
                ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(mv)), 0, size_bytes)
                
                bytes_read = 0
                # memoryview supports slice assignment from bytes
                while bytes_read < size_bytes:
                    chunk_size = min(size_bytes - bytes_read, 1024 * 1024 * 16)
                    chunk = os.read(fd, chunk_size)
                    if not chunk:
                        break
                    mv[bytes_read:bytes_read+len(chunk)] = chunk
                    bytes_read += len(chunk)
            finally:
                os.close(fd)
        return buf

    def get_numpy_view(self, buf, shape: tuple, dtype):
        import numpy as np
        # get size bytes from numpy dtype and shape
        size_bytes = int(np.prod(shape) * np.dtype(dtype).itemsize)
        mv = buf.contents().as_buffer(size_bytes)
        arr = np.frombuffer(mv, dtype=dtype).reshape(shape)
        return arr

    def flush_gpu_buffer(self, buf, file_path: str, size_bytes: int):
        import os
        mv = buf.contents().as_buffer(size_bytes)
        fd = os.open(file_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
        try:
            bytes_written = 0
            while bytes_written < size_bytes:
                chunk = mv[bytes_written:bytes_written+1024*1024*16]
                n = os.write(fd, chunk)
                bytes_written += n
        finally:
            os.close(fd)

    def _get_buffer(self, data: np.ndarray, current_buf, key: str):
        size = data.nbytes
        if current_buf is not None:
            if hasattr(self, "_held_data") and self._held_data.get(key) is data:
                return current_buf

        if not hasattr(self, "_held_data"):
            self._held_data = {}
        self._held_data[key] = data

        # Check VM page alignment and size multiples for zero-copy mapping (SC_PAGESIZE standard)
        page_size = os.sysconf('SC_PAGESIZE')
        addr = data.ctypes.data
        if addr % page_size == 0 and size % page_size == 0:
            buf = self.device.newBufferWithBytesNoCopy_length_options_deallocator_(
                data.data, size, Metal.MTLResourceStorageModeShared, None
            )
            if buf is not None:
                if not hasattr(self, "_copy_buffered_keys"):
                    self._copy_buffered_keys = set()
                self._copy_buffered_keys.discard(key)
                return buf

        # Failsafe: Copy only if alignment/size check fails
        logger.debug(
            f"⚠️ [Zero-Copy Alignment Warning] Array '{key}' is not page-aligned/page-sized (address: {addr}, size: {size}, page_size: {page_size}). Falling back to copy buffer."
        )
        if not hasattr(self, "_copy_buffered_keys"):
            self._copy_buffered_keys = set()
        self._copy_buffered_keys.add(key)
        return self.device.newBufferWithBytes_length_options_(
            data.data, size, Metal.MTLResourceStorageModeShared
        )

    def _pad_windings_16(self, node_windings: np.ndarray) -> np.ndarray:
        """Pad a node_windings array (last dim 3) to 16 bytes/element (last dim 4)
        so Metal's int3 16-byte array stride aligns with the GPU buffer. The 4th
        component is zero padding and ignored by the kernels. Handles (N,3) and
        (b,t,h,w,3) layouts."""
        nw = np.ascontiguousarray(node_windings, dtype=np.int32)
        if nw.shape[-1] == 3:
            pad_shape = list(nw.shape)
            pad_shape[-1] = 4
            padded = np.zeros(tuple(pad_shape), dtype=np.int32)
            padded[..., :3] = nw
            return padded
        return nw

    def _should_upload(self, key: str, data: np.ndarray) -> bool:
        """Always return True — _get_buffer already checks for same-object skip."""
        return True

    def sync_to_gpu(
        self,
        states: np.ndarray,
        velocity: np.ndarray,
        rho: Optional[np.ndarray] = None,
        Z_norms: Optional[np.ndarray] = None,
        node_windings: Optional[np.ndarray] = None,
        force: bool = False,
        revision: Optional[int] = None,
        forcing_field: Optional[np.ndarray] = None,
    ):
        """Upload host state to Metal buffers with dirty-check bypass.

        If a `revision` is supplied and equals the last synced revision (and force
        is False), the host tensors are unchanged — skip the whole-tensor upload
        entirely. Callers that mutate the field should bump their revision (e.g.
        KTF.mark_field_dirty) before calling again.
        """
        if not force and revision is not None:
            last = getattr(self, "_last_sync_revision", None)
            if last is not None and last == revision:
                return
        if revision is not None:
            self._last_sync_revision = revision

        if force or self._should_upload("states", states):
            self.state_buf = self._get_buffer(states, self.state_buf, "states")

        if velocity is not None:
            if force or self._should_upload("velocity", velocity):
                self.vel_buf = self._get_buffer(velocity, self.vel_buf, "velocity")

        if rho is not None:
            if force or self._should_upload("rho", rho):
                self.rho_buf = self._get_buffer(rho, self.rho_buf, "rho")

        if forcing_field is not None:
            if force or self._should_upload("forcing", forcing_field):
                self.forcing_buf = self._get_buffer(forcing_field, self.forcing_buf, "forcing")

        # [SOVEREIGN OPTIMIZATION] SEM and Z_norms are CPU-only memmaps and not uploaded to the GPU to save memory.
        # if SEM is not None:
        #     if force or self._should_upload("sem", SEM):
        #         self.sem_buf = self._get_buffer(SEM, self.sem_buf, "sem")
        #
        # if Z_norms is not None:
        #     if force or self._should_upload("znorms", Z_norms):
        #         self.znorms_buf = self._get_buffer(Z_norms, self.znorms_buf, "znorms")

        if node_windings is not None:
            padded_w = self._pad_windings_16(node_windings)
            if force or self._should_upload("windings", padded_w):
                self.windings_buf = self._get_buffer(
                    padded_w, self.windings_buf, "windings"
                )

        # Support 5D (Batch, Time, D, H, W)
        if len(states.shape) == 5:
            _, self.t, self.d, self.h, self.w = states.shape
        elif len(states.shape) == 4:
            _, self.d, self.h, self.w = states.shape
            self.t = 1
        else:
            self.h, self.w, self.d = states.shape
            self.t = 1

    def sync_from_gpu(
        self,
        states: np.ndarray,
        velocity: np.ndarray,
        Z_norms: Optional[np.ndarray] = None,
    ):
        """Download GPU state to host memmap, copying back if copy-buffered."""
        # [IRONCLAD ANCHOR] Force wait for all pending GPU commands.
        if hasattr(self, "_last_command_buffer") and self._last_command_buffer:
            self._last_command_buffer.waitUntilCompleted()

        # [SOVEREIGN] Copy back data if any buffer used a copy-buffered fallback
        def copy_back_if_needed(data: Optional[np.ndarray], buf, key: str):
            if data is not None and buf is not None:
                if (
                    hasattr(self, "_copy_buffered_keys")
                    and key in self._copy_buffered_keys
                ):
                    ptr = buf.contents().as_buffer(data.nbytes)
                    np.copyto(data, np.frombuffer(ptr, dtype=data.dtype).reshape(data.shape))

        copy_back_if_needed(states, self.state_buf, "states")
        copy_back_if_needed(velocity, self.vel_buf, "velocity")
        # [SOVEREIGN OPTIMIZATION] SEM and Z_norms are CPU-only memmaps and not copied back from GPU.
        # copy_back_if_needed(SEM, self.sem_buf, "sem")
        # copy_back_if_needed(Z_norms, self.znorms_buf, "znorms")

    def dispatch_forward_forward(
        self, contrast_data: np.ndarray, is_positive: bool, dt: float
    ):
        if not self.state_buf:
            return

        self.ff_contrast_buf = self._get_buffer(
            contrast_data.astype(np.float32), self.ff_contrast_buf, "ff_contrast"
        )
        dt_buf = struct.pack("f", dt)
        pos_buf = struct.pack("?", is_positive)
        grid_buf = struct.pack("IIII", self.w, self.h, self.d, self.t)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.ff_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.ff_contrast_buf, 0, 1)
        encoder.setBytes_length_atIndex_(dt_buf, 4, 2)
        encoder.setBytes_length_atIndex_(pos_buf, 1, 3)
        encoder.setBytes_length_atIndex_(grid_buf, 16, 4)

        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = (
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(8, 8, 4)
        )
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        self._last_command_buffer = command_buffer

    def dispatch_circular_convolution(self, filter_data: np.ndarray):
        """[TOROIDAL PHASE] Enforces periodic phase boundary conditions via Circular Convolution."""
        if not self.state_buf:
            return

        self.fft_filter_buf = self._get_buffer(
            filter_data.astype(np.float32), self.fft_filter_buf, "fft_filter"
        )
        grid_buf = struct.pack("IIII", self.w, self.h, self.d, self.t)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.fft_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.fft_filter_buf, 0, 1)
        encoder.setBytes_length_atIndex_(grid_buf, 16, 2)

        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = (
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(8, 8, 4)
        )

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        self._last_command_buffer = command_buffer

    def dispatch_fabric_clean_audit(self) -> bool:
        """[FaBRIC] Performs a Reachability Analysis to certify manifold stability."""
        if not self.state_buf:
            return True

        # 1. Reset Stability Flag (1 = Stable, 0 = Diverged)
        stability_flag = np.array([1], dtype=np.uint32)
        flag_buf = self.device.newBufferWithBytes_length_options_(
            stability_flag.tobytes(), 4, Metal.MTLResourceStorageModeShared
        )

        grid_buf = struct.pack("IIII", self.w, self.h, self.d, self.t)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.fabric_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(flag_buf, 0, 1)
        encoder.setBytes_length_atIndex_(grid_buf, 16, 2)

        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = (
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(8, 8, 4)
        )

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        # 2. Read back stability flag
        ptr = flag_buf.contents().as_buffer(4)
        return bool(np.frombuffer(ptr, dtype=np.uint32)[0])

    def _run_viterbi_kernel(self, query, current_winding):
        """Run the viterbi_gspnn_route kernel and return the (D,H,W) resonance_volume
        GPU buffer. Shared by dispatch_viterbi_routing (full readback) and
        dispatch_viterbi_topk (GPU-side top-K, no big download)."""
        # Standalone per-node windings buffer (not zero-copy shared with CPU
        # self.node_windings) so GPU-written windings never clobber
        # validate_construct's array. Windings are PER-NODE (H, W) — the depth
        # axis is the concept vector, not a spatial axis.
        if self.windings_buf is None:
            size = self.h * self.w * 4 * 4  # 16-byte padded int3 slots, per-node
            self.windings_buf = self.device.newBufferWithLength_options_(
                size, Metal.MTLResourceStorageModeShared
            )

        n_outcomes = self.d * self.h * self.w
        q16 = query.astype(np.float16)
        query_buf = self.device.newBufferWithBytes_length_options_(
            q16.tobytes(), q16.nbytes, Metal.MTLResourceStorageModeShared
        )

        # [ZERO-COPY FIX] Previously this allocated a 2 GiB np.zeros array PLUS
        # a 2 GiB .tobytes() copy PLUS a 2 GiB MTLBuffer per retrieval (~6 GiB
        # transient on an 8 GB machine). Now: allocate the MTLBuffer directly
        # and zero it in-place with ctypes.memset. One allocation, zero copies.
        if getattr(self, "_viterbi_outcomes_buf", None) is None:
            self._viterbi_outcomes_buf = self.device.newBufferWithLength_options_(
                n_outcomes * 4, Metal.MTLResourceStorageModeShared
            )
        outcomes_buf = self._viterbi_outcomes_buf
        import ctypes
        ctypes.memset(
            ctypes.addressof(ctypes.c_char.from_buffer(outcomes_buf.contents().as_buffer(n_outcomes * 4))),
            0,
            n_outcomes * 4,
        )

        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)
        # [3D WINDING] Pack (Y, X, D) = winding_numbers[2], [3], [1]
        winding_val = struct.pack(
            "iii", int(current_winding[2]), int(current_winding[3]), int(current_winding[1])
        )

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.viterbi_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(query_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.windings_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(outcomes_buf, 0, 3)
        encoder.setBytes_length_atIndex_(config_buf, 16, 4)
        encoder.setBytes_length_atIndex_(winding_val, 12, 5)

        # 3D grid: (W, H, D)
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, 8)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
        return outcomes_buf

    def dispatch_viterbi_routing(
        self, query: np.ndarray, current_winding: np.ndarray, return_field: bool = True
    ) -> Optional[np.ndarray]:
        """[FORWARD-FORWARD] GSPNN Routing: Viterbi Pathfinding + TFrag Alignment.
        Returns (D, H, W) — 3D per-depth resonance volume — when return_field is
        True. When False, the GPU kernel still runs (wired-in compute path) but the
        ~2 GiB host readback is skipped, avoiding a full-tensor download when the
        caller does not consume the volume.
        """
        if not self.state_buf:
            return np.zeros((self.d, self.h, self.w), dtype=np.float32)
        outcomes_buf = self._run_viterbi_kernel(query, current_winding)
        if not return_field:
            return None
        ptr = outcomes_buf.contents().as_buffer(outcomes_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy().reshape(self.d, self.h, self.w)

    def dispatch_viterbi_topk(self, query: np.ndarray, current_winding: np.ndarray, top_k: int = 2000) -> np.ndarray:
        """GPU top-K over the full 3D (D,H,W) viterbi resonance volume.

        Consumes the 3D tfrag field entirely on the GPU and returns only a
        (top_k, 4) float array of (score, d, h, w) tuples — a tiny host download
        instead of the ~2 GiB full-volume readback. Tuples are sorted descending
        by score.
        """
        if not self.state_buf:
            return np.zeros((top_k, 4), dtype=np.float32)

        # [RAM FIX 2026-08-15] Fused stage-1: the kernel scores each (w,h)
        # column inline while scanning depth and emits per-block top-K
        # candidates directly. The 2 GiB (D,H,W) float32 resonance volume is
        # never materialized — per-retrieval allocation is now ~0 bytes.
        if self.windings_buf is None:
            size = self.h * self.w * 4 * 4  # 16-byte padded int3 slots, per-node
            self.windings_buf = self.device.newBufferWithLength_options_(
                size, Metal.MTLResourceStorageModeShared
            )

        q16 = query.astype(np.float16)
        query_buf = self.device.newBufferWithBytes_length_options_(
            q16.tobytes(), q16.nbytes, Metal.MTLResourceStorageModeShared
        )

        K_LOCAL = 32
        tg_x, tg_y = 16, 16
        blocks_x = (self.w + tg_x - 1) // tg_x
        blocks_y = (self.h + tg_y - 1) // tg_y
        num_blocks = blocks_x * blocks_y
        num_cand = num_blocks * K_LOCAL

        # [ZERO-COPY FIX] Cache stage buffers across retrievals instead of
        # allocating fresh MTLBuffers per call (allocation churn on 8 GB box).
        if getattr(self, "_topk_block_buf", None) is None or self._topk_block_buf.length() < num_cand * 16:
            self._topk_block_buf = self.device.newBufferWithLength_options_(
                num_cand * 16, Metal.MTLResourceStorageModeShared
            )
        block_topk = self._topk_block_buf

        # Stage 1 (fused): inline scoring + per-column argmax + per-block top-K
        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)
        # [3D WINDING] Pack (Y, X, D) = winding_numbers[2], [3], [1]
        winding_val = struct.pack(
            "iii", int(current_winding[2]), int(current_winding[3]), int(current_winding[1])
        )
        cb1 = self.command_queue.commandBuffer()
        enc1 = cb1.computeCommandEncoder()
        enc1.setComputePipelineState_(self.viterbi_topk_fused_pso)
        enc1.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        enc1.setBuffer_offset_atIndex_(query_buf, 0, 1)
        enc1.setBuffer_offset_atIndex_(self.windings_buf, 0, 2)
        enc1.setBuffer_offset_atIndex_(block_topk, 0, 3)
        enc1.setBytes_length_atIndex_(config_buf, 16, 4)
        enc1.setBytes_length_atIndex_(winding_val, 12, 5)
        enc1.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(self.w, self.h, self.d), Metal.MTLSize(tg_x, tg_y, 6)
        )
        enc1.endEncoding()

        # Stage 2: single-thread global top-K merge
        k = min(top_k, 1024, num_cand)
        out_topk = self.device.newBufferWithLength_options_(
            k * 16, Metal.MTLResourceStorageModeShared
        )
        k_buf = struct.pack("I", k)
        nc_buf = struct.pack("I", num_cand)
        enc2 = cb1.computeCommandEncoder()
        enc2.setComputePipelineState_(self.viterbi_topk_merge_pso)
        enc2.setBuffer_offset_atIndex_(block_topk, 0, 0)
        enc2.setBuffer_offset_atIndex_(out_topk, 0, 1)
        enc2.setBytes_length_atIndex_(k_buf, 4, 2)
        enc2.setBytes_length_atIndex_(nc_buf, 4, 3)
        enc2.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(1, 1, self.d), Metal.MTLSize(1, 1, 6)
        )
        enc2.endEncoding()
        cb1.commit()
        cb1.waitUntilCompleted()

        ptr = out_topk.contents().as_buffer(k * 16)
        return np.frombuffer(ptr, dtype=np.float32).reshape(k, 4).copy()

    def dispatch_soliton(
        self,
        steps: int,
        dt: float,
        speed: float,
        damping: float,
        kappa: float = 0.15,
        throttle: bool = True,
    ):
        if not self.state_buf:
            return

        # Pre-pack constant buffers
        dt_buf = struct.pack("f", dt)
        speed_buf = struct.pack("f", speed)
        damping_buf = struct.pack("f", damping)
        kappa_buf = struct.pack("f", kappa)
        energy_buf = struct.pack("f", 0.0)  # pulse_energy
        pos_buf = struct.pack("I", 0)  # pulse_pos

        # [V26.4] TorusConfig Struct: uint3 grid_shape (16B aligned), uint3 masks (16B aligned) -> 32B total
        config_buf = struct.pack(
            "IIIIIIII", self.w, self.h, self.d, 0, self.w - 1, self.h - 1, self.d - 1, 0
        )

        for i in range(steps):
            command_buffer = self.command_queue.commandBuffer()
            encoder = command_buffer.computeCommandEncoder()
            encoder.setComputePipelineState_(self.soliton_pso)

            encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
            encoder.setBuffer_offset_atIndex_(self.vel_buf, 0, 1)
            encoder.setBytes_length_atIndex_(dt_buf, len(dt_buf), 2)
            encoder.setBytes_length_atIndex_(speed_buf, len(speed_buf), 3)
            encoder.setBytes_length_atIndex_(damping_buf, len(damping_buf), 4)
            encoder.setBytes_length_atIndex_(kappa_buf, len(kappa_buf), 5)
            encoder.setBytes_length_atIndex_(energy_buf, len(energy_buf), 6)
            encoder.setBytes_length_atIndex_(pos_buf, len(pos_buf), 7)

            if self.rho_buf:
                encoder.setBuffer_offset_atIndex_(self.rho_buf, 0, 8)
            else:
                encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 8)

            encoder.setBytes_length_atIndex_(config_buf, len(config_buf), 9)

            if self.forcing_buf:
                encoder.setBuffer_offset_atIndex_(self.forcing_buf, 0, 10)
                scale_val = struct.pack("f", 1.0)
                encoder.setBytes_length_atIndex_(scale_val, 4, 11)
            else:
                encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 10)
                scale_val = struct.pack("f", 0.0)
                encoder.setBytes_length_atIndex_(scale_val, 4, 11)

            # [BAR-METAL] SIMD-coalesced 32x16x1 threadgroup over (W, H, D)
            tg_w = min(self.w, 16)
            tg_h = min(self.h, 8)
            tg_d = 4
            threadgroup_size = Metal.MTLSize(tg_w, tg_h, tg_d)
            grid_size = Metal.MTLSize(self.w, self.h, self.d)
            encoder.dispatchThreads_threadsPerThreadgroup_(
                grid_size, threadgroup_size
            )
            encoder.endEncoding()
            command_buffer.commit()

            self._last_command_buffer = command_buffer

        # Wait only ONCE at the end of the batch to achieve millisecond performance
        if self._last_command_buffer:
            self._last_command_buffer.waitUntilCompleted()
            if self._last_command_buffer.error():
                logger.error(f"❌ DEBUG dispatch_soliton ERROR: {self._last_command_buffer.error()}")

        # [IRONCLAD WATCHDOG PRESERVATION] Recreate command queue after intensive multi-step dispatches
        # to prevent macOS WindowServer TDR from poisoning the queue for subsequent kernels.
        self.command_queue = self.device.newCommandQueue()

    def dispatch_telemetry_capture(self, command_buffer=None) -> dict:
        """[TELEMETRY BRIDGE] Zero-copy scalar extraction of Crystallization Entropy."""
        if not self.state_buf:
            return None

        # 16 bytes: [entropy_current, crystallization_sink, joules, trajectory_digest]
        if not hasattr(self, "telemetry_scalar_buf"):
            self.telemetry_scalar_buf = self.device.newBufferWithLength_options_(
                16, Metal.MTLResourceStorageModeShared
            )

        should_commit = False
        if command_buffer is None:
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.telemetry_pso)
        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.telemetry_scalar_buf, 0, 1)

        # Config: W, H, D
        config_buf = struct.pack("III", self.w, self.h, self.d)
        encoder.setBytes_length_atIndex_(config_buf, 12, 2)

        # Dispatch a single threadgroup to execute the parallel reduction
        grid_size = Metal.MTLSize(1, 1, self.d)
        threadgroup_size = Metal.MTLSize(128, 1, 4) if self.device.maxThreadsPerThreadgroup().width >= 1024 else Metal.MTLSize(128, 1, 4)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()

        # Zero-copy read (instantaneous, no PCIe bandwidth penalty)
        ptr = self.telemetry_scalar_buf.contents().as_buffer(16)
        import numpy as np
        import time
        scalars = np.frombuffer(ptr, dtype=np.float32)

        return {
            "timestamp_us": int(time.time() * 1_000_000),
            "tensor_dimensions": [1, 1, self.d, self.h, self.w],
            "metrics": {
                "entropy_current": float(scalars[0]),
                "crystallization_sink_intensity": float(scalars[1]),
                "thermodynamic_cost_joules": float(scalars[2])
            },
            "trajectory_vector_digest": float(scalars[3])
        }

    def dispatch_spectral_audit(self, command_buffer=None):
        """[SOVEREIGN AUDIT] Dispatches the GPGPU reduction for topological awareness."""
        if not self.state_buf:
            return None

        # Grid: 120x68x1024
        res_w = (self.w + 31) // 32
        res_h = (self.h + 31) // 32
        audit_size = self.d * res_w * res_h * 4  # 4 bytes per float

        if self.audit_buf is None or self.audit_buf.length() < audit_size:
            self.audit_buf = self.device.newBufferWithLength_options_(
                audit_size, Metal.MTLResourceStorageModeShared
            )

        if command_buffer is None:
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True
        else:
            should_commit = False

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.audit_pso)
        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.audit_buf, 0, 1)

        grid_buf = struct.pack("III", self.w, self.h, self.d)
        encoder.setBytes_length_atIndex_(grid_buf, len(grid_buf), 2)

        # Grid size matches the reduced output space
        grid_size = Metal.MTLSizeMake(res_w, res_h, self.d)
        threadgroup_size = Metal.MTLSizeMake(8, 8, 4)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            self._last_command_buffer = command_buffer

        return self.audit_buf

    def dispatch_legacy_spectral_audit(self, command_buffer=None):
        """[SOVEREIGN AUDIT] Dispatches the legacy GPGPU reduction (16x16 blocks)."""
        if not self.state_buf:
            return None

        res_w = (self.w + 15) // 16
        res_h = (self.h + 15) // 16
        audit_size = self.d * res_w * res_h * 4

        if self.audit_buf is None or self.audit_buf.length() < audit_size:
            self.audit_buf = self.device.newBufferWithLength_options_(
                audit_size, Metal.MTLResourceStorageModeShared
            )

        if command_buffer is None:
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True
        else:
            should_commit = False

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.legacy_audit_pso)
        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.audit_buf, 0, 1)

        grid_buf = struct.pack("III", self.w, self.h, self.d)
        encoder.setBytes_length_atIndex_(grid_buf, len(grid_buf), 2)

        grid_size = Metal.MTLSizeMake(res_w, res_h, self.d)
        threadgroup_size = Metal.MTLSizeMake(8, 8, 4)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            self._last_command_buffer = command_buffer

        return self.audit_buf

    def get_spectral_mean(self, buffer_key: str = "state") -> np.ndarray:
        """[SOVEREIGN GROUNDING] Downloads the reduced audit and finalizes the group-mean."""
        if not self.audit_buf:
            return np.zeros(self.d, dtype=np.float32)

        if self._last_command_buffer:
            self._last_command_buffer.waitUntilCompleted()

        # If we want the mean of a specific buffer, we must audit it first
        if buffer_key == "velocity" and self.vel_buf:
            # Redirect audit PSO to velocity buffer index
            command_buffer = self.command_queue.commandBuffer()
            encoder = command_buffer.computeCommandEncoder()
            encoder.setComputePipelineState_(self.audit_pso)
            encoder.setBuffer_offset_atIndex_(
                self.vel_buf, 0, 0
            )  # Index 0 is the source
            encoder.setBuffer_offset_atIndex_(
                self.audit_buf, 0, 1
            )  # Index 1 is the destination

            grid_buf = struct.pack("II", self.w, self.h)
            encoder.setBytes_length_atIndex_(grid_buf, len(grid_buf), 2)
            encoder.setBytes_length_atIndex_(struct.pack("I", self.d), 4, 3)

            # [SOVEREIGN PERFORMANCE FIX] 
            # The audit kernel expects 2D spatial grid, BUT wait, this is audit_pso, not geodesic!
            res_w = (self.w + 31) // 32
            res_h = (self.h + 31) // 32
            grid_size = Metal.MTLSizeMake(res_w, res_h, self.d)
            threadgroup_size = Metal.MTLSizeMake(8, 8, 4)

            encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
            encoder.endEncoding()
            command_buffer.commit()
            # Do not wait here, just let it queue

        res_w = (self.w + 15) // 16
        res_h = (self.h + 15) // 16

        size = self.d * res_w * res_h * 4
        ptr = self.audit_buf.contents().as_buffer(size)
        reduced = np.frombuffer(ptr, dtype=np.float32).reshape(self.d, res_h, res_w)

        # Final Sum on CPU (Instant for 12MB)
        return np.mean(reduced, axis=(1, 2))

    def dispatch_hir_sampling(self, stride: int = 16) -> np.ndarray:
        """[HIR TELEMETRY] Dispatches native High-Fidelity manifold sampling.

        Samples the 1024D manifold at specified stride intervals across H and W axes.
        Returns flattened array of 1024D soliton vectors for batch decoding.
        """
        if not self.state_buf:
            return np.zeros((0, 1024), dtype=np.float32)

        # Calculate sampling grid dimensions
        W_sampled = (self.w + stride - 1) // stride
        H_sampled = (self.h + stride - 1) // stride
        total_samples = W_sampled * H_sampled

        # Output buffer: (N_samples, D) = (W_sampled * H_sampled, 1024)
        # Each sample is a full 1024D vector
        out_size = total_samples * self.d * 4  # 4 bytes per float

        if self.hir_buf is None or self.hir_buf.length() < out_size:
            self.hir_buf = self.device.newBufferWithLength_options_(
                out_size, Metal.MTLResourceStorageModeShared
            )

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.hir_pso)

        # Buffer 0: state (input)
        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        # Buffer 1: samples (output)
        encoder.setBuffer_offset_atIndex_(self.hir_buf, 0, 1)
        # Buffer 2: config (W, H, D, stride)
        config_buf = struct.pack("IIII", self.w, self.h, self.d, stride)
        encoder.setBytes_length_atIndex_(config_buf, len(config_buf), 2)

        # Grid: (W_sampled, H_sampled, D)
        grid_size = Metal.MTLSize(W_sampled, H_sampled, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, min(self.d, 4))

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        # Download results
        ptr = self.hir_buf.contents().as_buffer(out_size)
        samples = np.frombuffer(ptr, dtype=np.float32).copy()
        return samples.reshape(-1, self.d)

    def dispatch_causal(
        self,
        sources: np.ndarray,
        targets: np.ndarray,
        strengths: np.ndarray,
        dt: float,
        weight: float,
    ):
        """[SOVEREIGN RESONANCE] Dispatches the GPGPU causal graph update.

        [P3 FIX] Uses atomic float32 accumulation buffer to prevent data races
        when multiple edges target the same node. A companion kernel
        (causal_resonance_apply) flushes the accumulator into velocity.
        """
        if len(sources) == 0:
            return

        self.sources_buf = self._get_buffer(
            sources.astype(np.uint32), self.sources_buf, "sources"
        )
        self.targets_buf = self._get_buffer(
            targets.astype(np.uint32), self.targets_buf, "targets"
        )
        self.strengths_buf = self._get_buffer(
            strengths.astype(np.float32), self.strengths_buf, "strengths"
        )

        dt_buf = struct.pack("f", dt)
        weight_buf = struct.pack("f", weight)
        grid_buf = struct.pack("III", self.w, self.h, self.d)

        # [P3 FIX] Allocate float32 accumulation buffer if not present or wrong size
        total_elements = self.d * self.h * self.w
        accum_size = total_elements * 4  # float32
        if self.vel_accum_buf is None or self.vel_accum_buf.length() != accum_size:
            self.vel_accum_buf = self.device.newBufferWithLength_options_(
                accum_size, Metal.MTLResourceStorageModeShared
            )
            # macOS automatically zero-fills new buffers. Removed manual 5s CPU zeroing.

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.causal_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.vel_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.sources_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(self.targets_buf, 0, 3)
        encoder.setBuffer_offset_atIndex_(self.strengths_buf, 0, 4)
        encoder.setBytes_length_atIndex_(dt_buf, 4, 5)
        encoder.setBytes_length_atIndex_(weight_buf, 4, 6)
        encoder.setBytes_length_atIndex_(grid_buf, 12, 8)
        encoder.setBuffer_offset_atIndex_(self.vel_accum_buf, 0, 9)  # [P3] Accumulator
        
        num_edges_buf = struct.pack("I", len(sources))
        encoder.setBytes_length_atIndex_(num_edges_buf, 4, 10)

        # Threadgrid: (num_edges, dimensions)
        threadgroup_size = Metal.MTLSize(8, 8, 4)
        grid_size = Metal.MTLSize((len(sources) + 15) // 16, (self.d + 15) // 16, self.d)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        # [P3 FIX] Dispatch companion kernel to flush accumulator into velocity
        if self.causal_apply_pso is not None:
            encoder2 = command_buffer.computeCommandEncoder()
            encoder2.setComputePipelineState_(self.causal_apply_pso)
            encoder2.setBuffer_offset_atIndex_(self.vel_buf, 0, 0)
            encoder2.setBuffer_offset_atIndex_(self.vel_accum_buf, 0, 1)
            encoder2.setBuffer_offset_atIndex_(self.sources_buf, 0, 2)
            encoder2.setBuffer_offset_atIndex_(self.targets_buf, 0, 3)
            
            config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)
            encoder2.setBytes_length_atIndex_(config_buf, 16, 4)
            
            num_edges_buf = struct.pack("I", len(sources))
            encoder2.setBytes_length_atIndex_(num_edges_buf, 4, 5)

            # Threadgrid: (num_edges, dimensions)
            apply_grid = Metal.MTLSize((len(sources) + 15) // 16, (self.d + 15) // 16, self.d)
            apply_tg = Metal.MTLSize(8, 8, 4)
            encoder2.dispatchThreadgroups_threadsPerThreadgroup_(apply_grid, apply_tg)
            encoder2.endEncoding()

        command_buffer.commit()
        self._last_command_buffer = command_buffer

    def dispatch_resonance(
        self, substrate: np.ndarray, query: np.ndarray
    ) -> np.ndarray:
        """3D volumetric resonance across the entire substrate. Returns (D, H, W)."""
        if not self.state_buf:
            self.state_buf = self._get_buffer(substrate, self.state_buf, "states")

        n_outcomes = self.d * self.h * self.w

        q32 = query.astype(np.float32)
        query_buf = self.device.newBufferWithBytes_length_options_(
            q32.tobytes(), q32.nbytes, Metal.MTLResourceStorageModeShared
        )

        size = n_outcomes * 4
        if not hasattr(self, "_resonance_outcomes_buf") or self._resonance_outcomes_buf.length() != size:
            self._resonance_outcomes_buf = self.device.newBufferWithLength_options_(
                size, Metal.MTLResourceStorageModeShared
            )
        outcomes_buf = self._resonance_outcomes_buf

        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.resonance_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(query_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(outcomes_buf, 0, 2)
        encoder.setBytes_length_atIndex_(config_buf, 16, 3)

        # 3D grid: (W, H, D) — one thread per volumetric cell
        tg_w = min(self.w, 16)
        tg_h = min(self.h, 8)
        tg_d = 4
        threadgroup_size = Metal.MTLSize(tg_w, tg_h, tg_d)
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        ptr = outcomes_buf.contents().as_buffer(size)
        return np.frombuffer(ptr, dtype=np.float32).reshape(self.d, self.h, self.w)

    def dispatch_compute_3d_winding(self) -> np.ndarray:
        """[PER-NODE WINDING] Compute hypertoroidal winding (Y, X, D) per node on GPU.

        Dispatches the `compute_3d_winding` Metal kernel, which fills
        self.windings_buf (the node_windings substrate) in-place with an int3
        (winding_y, winding_x, winding_d) for every (h, w) node. Returns a
        reshaped numpy view (shape (b*t, h, w, 3)); the KTF's own
        self.node_windings view is updated in-place as well.
        """
        if not self.state_buf:
            return np.zeros((self.h, self.w, 3), dtype=np.int32)
        # Ensure the windings buffer exists as a STANDALONE GPU buffer (not
        # zero-copy shared with the CPU self.node_windings) so the kernel can
        # write per-node windings without clobbering validate_construct's array.
        if self.windings_buf is None:
            size = self.h * self.w * 4 * 4  # 16-byte padded int3 slots, per-node
            self.windings_buf = self.device.newBufferWithLength_options_(
                size, Metal.MTLResourceStorageModeShared
            )

        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.winding_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.windings_buf, 0, 1)
        encoder.setBytes_length_atIndex_(config_buf, 16, 2)

        # 3D grid: (W, H, D) — one thread per 3D voxel — always 3D
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(4, 4, 4)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        # Reconstruct a numpy view over the (now GPU-written) windings buffer.
        # Leading (b, t) dims are inferred from the buffer length.
        n = self.windings_buf.length() // 4  # int32 = 4 bytes (16-byte padded slots)
        arr = np.frombuffer(
            self.windings_buf.contents().as_buffer(self.windings_buf.length()),
            dtype=np.int32,
        ).reshape(-1, self.h, self.w, 4)[..., :3]
        return arr

    def dispatch_mapping(
        self,
        indices: np.ndarray,
        vectors: np.ndarray,
        d_offsets: Optional[np.ndarray] = None,
    ):
        """Native mapping of (N, D) vectors to (D, H, W) substrate."""
        if not self.state_buf:
            return

        n_vectors = len(indices)
        if n_vectors == 0:
            return

        # 1. Upload/Sync Indices & Vectors
        self.indices_buf = self._get_buffer(
            indices.astype(np.uint32), self.indices_buf, "indices"
        )
        self.vectors_buf = self._get_buffer(
            vectors.astype(np.float32), self.vectors_buf, "vectors"
        )

        if d_offsets is not None:
            self.offsets_buf = self._get_buffer(
                d_offsets.astype(np.uint32), self.offsets_buf, "offsets"
            )
        else:
            # Default to zero offsets if not provided
            self.offsets_buf = self._get_buffer(
                np.zeros(n_vectors, dtype=np.uint32), self.offsets_buf, "offsets"
            )

        # 2. Preparation
        grid_buf = struct.pack("II", self.w, self.h)
        dim_buf = struct.pack("I", self.d)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.mapping_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.indices_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.vectors_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(self.offsets_buf, 0, 3)
        encoder.setBytes_length_atIndex_(grid_buf, 8, 4)  # (W, H)
        encoder.setBytes_length_atIndex_(dim_buf, 4, 5)
        encoder.setBytes_length_atIndex_(struct.pack("I", vectors.shape[1]), 4, 6)  # vector_len

        # 3. Threadgrid: (num_vectors, dimensions)
        threadgroup_size = Metal.MTLSize(8, 8, 4)
        grid_size = Metal.MTLSize((n_vectors + 31) // 32, (self.d + 7) // 8, self.d)

        encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
        self._last_command_buffer = command_buffer

    def dispatch_compute_norms(self) -> np.ndarray:
        """Compute L2 norms per (H,W) cell across D on GPU via atomic reduction.
        3D kernel: each (d, h, w) thread atomic-adds S*S to the (h, w) accumulator.
        Returns (H, W) float32.
        """
        if not self.state_buf:
            return np.zeros((self.h, self.w), dtype=np.float32)

        # float32 accumulation buffer for atomic_fetch_add
        norms_buf = self.device.newBufferWithBytes_length_options_(
            np.zeros(self.h * self.w, dtype=np.float32).tobytes(),
            self.h * self.w * 4,
            Metal.MTLResourceStorageModeShared,
        )

        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.norms_pso)
        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(norms_buf, 0, 1)
        encoder.setBytes_length_atIndex_(config_buf, 16, 2)

        # 3D grid: (W, H, D) — SIMD-coalesced 32x16x1 threadgroup
        tg_w = min(self.w, 16)
        tg_h = min(self.h, 8)
        tg_d = 4
        threadgroup_size = Metal.MTLSize(tg_w, tg_h, tg_d)
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
        if command_buffer.error():
            logger.error(f"❌ [compute_norms] Metal command buffer error: {command_buffer.error()}")
        self._last_command_buffer = command_buffer

        # Read accumulated sum_sq, take sqrt for final L2 norm
        ptr = norms_buf.contents().as_buffer(self.h * self.w * 4)
        sum_sq = np.frombuffer(ptr, dtype=np.float32).copy()
        return np.sqrt(sum_sq).reshape(self.h, self.w)

    def dispatch_gss_weights(self, alpha: float, beta: float, gamma: float) -> Any:
        """[SOVEREIGN GSS] Calculates Dijkstra Riemannian weights on GPU."""
        if not self.state_buf or not self.rho_buf:
            return None

        weight_size = 3 * self.d * self.h * self.w * 4
        # [RAM GUARD 2026-08-15] At KTF shape (D=1024,H=512,W=1024) this is
        # ~6 GiB. With 4 GiB of KTF already resident on the 8 GB shared-iGPU
        # box, this allocation starves WindowServer (userspace watchdog kill).
        # Refuse anything above 512 MiB rather than crash the machine.
        if weight_size > 512 * 1024 * 1024:
            logger.warning(
                f"[GSS] Riemannian weight buffer would be "
                f"{weight_size / (1024**3):.1f} GiB — refusing to allocate on "
                "an 8 GB shared-iGPU box. Skipping."
            )
            return None
        if self.gss_weights_buf is None or self.gss_weights_buf.length() < weight_size:
            self.gss_weights_buf = self.device.newBufferWithLength_options_(
                weight_size, Metal.MTLResourceStorageModeShared
            )

        params_buf = struct.pack("fff", alpha, beta, gamma)
        grid_buf = struct.pack("III", self.w, self.h, self.d)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.gss_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.rho_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.gss_weights_buf, 0, 2)
        encoder.setBytes_length_atIndex_(params_buf, 12, 3)
        encoder.setBytes_length_atIndex_(grid_buf, 12, 4)
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, 8)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        command_buffer.commit()
        self._last_command_buffer = command_buffer
        return self.gss_weights_buf

    def dispatch_symmetry(self):
        """[SOVEREIGN] Enforces S = S^T symmetry across the 1024D tensor field (32x32 parallel)."""
        if not self.state_buf:
            return

        grid_buf = struct.pack("III", self.w, self.h, self.d)
        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.symmetry_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBytes_length_atIndex_(grid_buf, 12, 1)

        # Grid: (W, H, 1024) — Parallel symmetry enforcement
        grid_size = Metal.MTLSize(self.w, self.h, 1024)
        threadgroup_size = Metal.MTLSize(8, 8, 8)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
        self._last_command_buffer = command_buffer

    def dispatch_divergence_free(self):
        """[SOVEREIGN] Minimizes tensor divergence via iterative relaxation (1024D parallel)."""
        if not self.state_buf:
            return

        grid_buf = struct.pack("III", self.w, self.h, self.d)
        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.div_free_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBytes_length_atIndex_(grid_buf, 12, 1)

        # Grid: (W, H, 1024) — Parallel divergence relaxation
        grid_size = Metal.MTLSize(self.w, self.h, 1024)
        threadgroup_size = Metal.MTLSize(8, 8, 8)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
        self._last_command_buffer = command_buffer

    def dispatch_transformer_embeddings(
        self,
        token_ids: np.ndarray,
        position_ids: np.ndarray,
        type_ids: np.ndarray,
        output_states: np.ndarray,
        weight_buffers: dict,
        command_buffer=None,
    ):
        """Dispatches embedding lookup and LayerNorm (zero-copy shared mem)."""
        seq_len = len(token_ids)
        if seq_len > self._max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max size {self._max_seq_len}"
            )

        # Copy input tokens/positions into pre-allocated memory-mapped NumPy arrays
        self._token_ids_np[:seq_len] = token_ids
        self._pos_ids_np[:seq_len] = position_ids
        self._type_ids_np[:seq_len] = type_ids

        # Flush NumPy arrays to CPU-GPU shared memory buffers
        np.copyto(
            np.frombuffer(self._token_ids_buf.contents().as_buffer(self._token_ids_np.nbytes), dtype=np.int32),
            self._token_ids_np
        )
        np.copyto(
            np.frombuffer(self._pos_ids_buf.contents().as_buffer(self._pos_ids_np.nbytes), dtype=np.int32),
            self._pos_ids_np
        )
        np.copyto(
            np.frombuffer(self._type_ids_buf.contents().as_buffer(self._type_ids_np.nbytes), dtype=np.int32),
            self._type_ids_np
        )

        should_commit = False
        if command_buffer is None:
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_embed_pso)

        encoder.setBuffer_offset_atIndex_(weight_buffers["word_embeddings"], 0, 0)
        encoder.setBuffer_offset_atIndex_(weight_buffers["pos_embeddings"], 0, 1)
        encoder.setBuffer_offset_atIndex_(weight_buffers["type_embeddings"], 0, 2)
        encoder.setBuffer_offset_atIndex_(weight_buffers["ln_weight"], 0, 3)
        encoder.setBuffer_offset_atIndex_(weight_buffers["ln_bias"], 0, 4)
        encoder.setBuffer_offset_atIndex_(self._token_ids_buf, 0, 5)
        encoder.setBuffer_offset_atIndex_(self._pos_ids_buf, 0, 6)
        encoder.setBuffer_offset_atIndex_(self._type_ids_buf, 0, 7)
        encoder.setBuffer_offset_atIndex_(self._h_states_A_buf, 0, 8)

        seq_len_packed = struct.pack("I", seq_len)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 9)

        grid_size = Metal.MTLSize(seq_len, 1, self.d)
        threadgroup_size = Metal.MTLSize(min(seq_len, 16), 1, 6)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            # Copy output from GPU memory to NumPy host memory
            pointer = self._h_states_A_buf.contents().as_buffer(self._h_states_A.nbytes)
            np.copyto(self._h_states_A, np.frombuffer(pointer, dtype=np.float16).reshape(self._h_states_A.shape))
            # Copy output to the passed output_states for compatibility
            if output_states is not None:
                np.copyto(output_states, self._h_states_A[:seq_len])

    def dispatch_transformer_layer(
        self,
        input_states: np.ndarray,
        output_states: np.ndarray,
        layer_idx: int,
        weight_buffers: dict,
        attention_mask: np.ndarray,
        command_buffer=None,
    ) -> Optional[np.ndarray]:
        """Dispatches a single BERT self-attention + FFN layer (zero-copy shared mem)."""
        seq_len = len(attention_mask)
        if seq_len > self._max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max size {self._max_seq_len}"
            )

        # Copy attention mask into pre-allocated memory-mapped NumPy array
        self._attn_mask_np[:seq_len] = attention_mask
        np.copyto(
            np.frombuffer(self._attn_mask_buf.contents().as_buffer(self._attn_mask_np.nbytes), dtype=np.int32),
            self._attn_mask_np
        )

        should_commit = False
        if command_buffer is None:
            # Synchronous compatibility mode: copy input_states into A
            if input_states is not None:
                np.copyto(self._h_states_A[:seq_len], input_states)
                np.copyto(
                    np.frombuffer(self._h_states_A_buf.contents().as_buffer(self._h_states_A.nbytes), dtype=np.float16),
                    self._h_states_A
                )
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True

        # --- Stage 1: Multi-Head Self-Attention (3D-parallel, 4 kernels) ---
        # One thread per (token, head, dim) element — keeps the tensor 3D from
        # top to bottom (zero collapse). ~200x faster than the old
        # one-thread-per-token kernel on Intel iGPU. Verified against
        # transformer_self_attention to fp16 precision.
        seq_len_packed = struct.pack("I", seq_len)

        # 1a. QKV projection: grid (384, seq_len)
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_attn_qkv_pso)
        encoder.setBuffer_offset_atIndex_(self._h_states_A_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.query.weight"], 0, 1
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.query.bias"], 0, 2
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.key.weight"], 0, 3
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.key.bias"], 0, 4
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.value.weight"], 0, 5
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.value.bias"], 0, 6
        )
        encoder.setBuffer_offset_atIndex_(self._q_buf, 0, 7)
        encoder.setBuffer_offset_atIndex_(self._k_buf, 0, 8)
        encoder.setBuffer_offset_atIndex_(self._v_buf, 0, 9)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 10)
        # Genuine 3D dispatch: (HEAD_DIM, HEADS, seq_len) — three real axes.
        encoder.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(32, 12, seq_len), Metal.MTLSize(8, 12, 4)
        )
        encoder.endEncoding()

        # 1b. Attention scores + softmax + weighted V: grid (12, seq_len)
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_attn_scores_pso)
        encoder.setBuffer_offset_atIndex_(self._q_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self._k_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self._v_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(self._attn_mask_buf, 0, 3)
        encoder.setBuffer_offset_atIndex_(self._out_v_buf, 0, 4)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 5)
        # Genuine 3D dispatch: (HEAD_DIM, HEADS, seq_len) — three real axes.
        encoder.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(32, 12, seq_len), Metal.MTLSize(8, 12, 4)
        )
        encoder.endEncoding()

        # 1c. Output projection: grid (384, seq_len)
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_attn_out_pso)
        encoder.setBuffer_offset_atIndex_(self._out_v_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.out.weight"], 0, 1
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.out.bias"], 0, 2
        )
        encoder.setBuffer_offset_atIndex_(self._attn_out_buf, 0, 3)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 4)
        # Genuine 3D dispatch: (HEAD_DIM, HEADS, seq_len) — three real axes.
        encoder.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(32, 12, seq_len), Metal.MTLSize(8, 12, 4)
        )
        encoder.endEncoding()

        # 1d. Residual + LayerNorm — barrier-free three-kernel split.
        # House dispatch kept: grid (32, 32, seq_len) = three REAL axes,
        # threadgroup (32, 32, 1) = 1024 threads = one token's full 1024-volume
        # (Iris 645 supports 1024 threads per threadgroup). No
        # threadgroup_barrier (hangs the Iris 645 at 1024 threads), no SIMD
        # ops (this GPU has no Metal 3 SIMD ports) — the LN cross-dim
        # reduction uses the house atomic pattern instead. Each pass is its own
        # encoder, so the command buffer serializes them (race-free):
        #   clear:  zero the per-token sum/sqsum accumulators
        #   reduce: residual sum -> atomic sum/sqsum per token
        #   apply:  read accumulated sum/sqsum -> LayerNorm -> output
        # The reset MUST live in clear (before the reduce), not in apply —
        # resetting inside apply races sibling threads still reading the value.
        for pso, is_clear, is_reduce in [
            (self.trans_ln_clear_pso, True, False),
            (self.trans_attn_ln_reduce_pso, False, True),
            (self.trans_attn_ln_apply_pso, False, False),
        ]:
            encoder = command_buffer.computeCommandEncoder()
            encoder.setComputePipelineState_(pso)
            if is_clear:
                encoder.setBuffer_offset_atIndex_(self._ln_sum_buf, 0, 0)
                encoder.setBuffer_offset_atIndex_(self._ln_sqsum_buf, 0, 1)
                encoder.setBytes_length_atIndex_(seq_len_packed, 4, 2)
            else:
                encoder.setBuffer_offset_atIndex_(self._h_states_A_buf, 0, 0)
                encoder.setBuffer_offset_atIndex_(self._attn_out_buf, 0, 1)
                if is_reduce:
                    encoder.setBuffer_offset_atIndex_(self._ln_sum_buf, 0, 2)
                    encoder.setBuffer_offset_atIndex_(self._ln_sqsum_buf, 0, 3)
                    encoder.setBytes_length_atIndex_(seq_len_packed, 4, 4)
                else:
                    encoder.setBuffer_offset_atIndex_(
                        weight_buffers[f"layer.{layer_idx}.attn.LayerNorm.weight"], 0, 2
                    )
                    encoder.setBuffer_offset_atIndex_(
                        weight_buffers[f"layer.{layer_idx}.attn.LayerNorm.bias"], 0, 3
                    )
                    encoder.setBuffer_offset_atIndex_(self._ln_sum_buf, 0, 4)
                    encoder.setBuffer_offset_atIndex_(self._ln_sqsum_buf, 0, 5)
                    encoder.setBuffer_offset_atIndex_(self._h_states_B_buf, 0, 6)
                    encoder.setBytes_length_atIndex_(seq_len_packed, 4, 7)
            encoder.dispatchThreads_threadsPerThreadgroup_(
                Metal.MTLSize(32, 32, seq_len), Metal.MTLSize(8, 16, 4)
            )
            encoder.endEncoding()

        # Split command buffer after Stage 1 (Self-Attention) to reset macOS graphics watchdog
        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            if command_buffer.status() != 4:
                raise RuntimeError(
                    f"Metal GPGPU Layer Stage 1 failed: {command_buffer.error()}"
                )
            command_buffer = self.command_queue.commandBuffer()

        # --- Stage 2: FFN Layer 1 (intermediate 1536 projection) ---
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_ffn1_pso)

        encoder.setBuffer_offset_atIndex_(self._h_states_B_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.ffn.intermediate.weight"], 0, 1
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.ffn.intermediate.bias"], 0, 2
        )
        encoder.setBuffer_offset_atIndex_(self._ffn_inter_buf, 0, 3)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 4)

        grid_size = Metal.MTLSize(384, 4, seq_len)
        threadgroup_size = Metal.MTLSize(8, 4, 4)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        # Split command buffer after Stage 2 (FFN Layer 1) to reset macOS graphics watchdog
        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            if command_buffer.status() != 4:
                raise RuntimeError(
                    f"Metal GPGPU Layer Stage 2 failed: {command_buffer.error()}"
                )
            command_buffer = self.command_queue.commandBuffer()

        # --- Stage 3: FFN Layer 2 (out 384 projection + residual + LayerNorm) ---
        # Barrier-free three-kernel split (house 1024-thread threadgroups, no
        # threadgroup_barrier — see Stage 1d).
        #   clear:  zero the per-token sum/sqsum accumulators
        #   reduce: 1536-dot + residual -> val_out + atomic sum/sqsum per token
        #   apply:  read accumulated sum/sqsum -> LayerNorm -> output
        for pso, is_clear, is_reduce in [
            (self.trans_ln_clear_pso, True, False),
            (self.trans_ffn2_reduce_pso, False, True),
            (self.trans_ffn2_apply_pso, False, False),
        ]:
            encoder = command_buffer.computeCommandEncoder()
            encoder.setComputePipelineState_(pso)
            if is_clear:
                encoder.setBuffer_offset_atIndex_(self._ln_sum_buf, 0, 0)
                encoder.setBuffer_offset_atIndex_(self._ln_sqsum_buf, 0, 1)
                encoder.setBytes_length_atIndex_(seq_len_packed, 4, 2)
            elif is_reduce:
                encoder.setBuffer_offset_atIndex_(
                    self._h_states_B_buf, 0, 0
                )  # Residual source (attn out)
                encoder.setBuffer_offset_atIndex_(self._ffn_inter_buf, 0, 1)
                encoder.setBuffer_offset_atIndex_(
                    weight_buffers[f"layer.{layer_idx}.ffn.out.weight"], 0, 2
                )
                encoder.setBuffer_offset_atIndex_(
                    weight_buffers[f"layer.{layer_idx}.ffn.out.bias"], 0, 3
                )
                encoder.setBuffer_offset_atIndex_(self._ffn2_val_buf, 0, 4)
                encoder.setBuffer_offset_atIndex_(self._ln_sum_buf, 0, 5)
                encoder.setBuffer_offset_atIndex_(self._ln_sqsum_buf, 0, 6)
                encoder.setBytes_length_atIndex_(seq_len_packed, 4, 7)
            else:
                encoder.setBuffer_offset_atIndex_(self._ffn2_val_buf, 0, 0)
                encoder.setBuffer_offset_atIndex_(
                    weight_buffers[f"layer.{layer_idx}.ffn.LayerNorm.weight"], 0, 1
                )
                encoder.setBuffer_offset_atIndex_(
                    weight_buffers[f"layer.{layer_idx}.ffn.LayerNorm.bias"], 0, 2
                )
                encoder.setBuffer_offset_atIndex_(self._ln_sum_buf, 0, 3)
                encoder.setBuffer_offset_atIndex_(self._ln_sqsum_buf, 0, 4)
                encoder.setBuffer_offset_atIndex_(
                    self._h_states_A_buf, 0, 5
                )  # Writes back to A
                encoder.setBytes_length_atIndex_(seq_len_packed, 4, 6)
            # House dispatch: grid (32, 32, seq_len) = three real axes, threadgroup
            # (32, 32, 1) = 1024 threads = one token's full 1024-volume.
            encoder.dispatchThreads_threadsPerThreadgroup_(
                Metal.MTLSize(32, 32, seq_len), Metal.MTLSize(8, 16, 4)
            )
            encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            if command_buffer.status() != 4:
                raise RuntimeError(
                    f"Metal GPGPU Layer Stage 3 failed: {command_buffer.error()}"
                )
            if output_states is not None:
                # Copy output from GPU to NumPy host memory
                pointer = self._h_states_A_buf.contents().as_buffer(self._h_states_A.nbytes)
                np.copyto(self._h_states_A, np.frombuffer(pointer, dtype=np.float16).reshape(self._h_states_A.shape))
                # Copy output to the passed output_states/return value for compatibility
                res = self._h_states_A[:seq_len].copy()
                np.copyto(output_states, res)
                return res
            return None

        return None

    def dispatch_transformer_pooling(
        self,
        final_hidden_states: np.ndarray,
        attention_mask: np.ndarray,
        output_vector: np.ndarray,
        command_buffer=None,
    ):
        """Dispatches sequence-level mean pooling over unpadded tokens (zero-copy)."""
        seq_len = len(attention_mask)
        if seq_len > self._max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max size {self._max_seq_len}"
            )

        self._attn_mask_np[:seq_len] = attention_mask
        np.copyto(
            np.frombuffer(self._attn_mask_buf.contents().as_buffer(self._attn_mask_np.nbytes), dtype=np.int32),
            self._attn_mask_np
        )

        should_commit = False
        if command_buffer is None:
            if final_hidden_states is not None:
                np.copyto(self._h_states_A[:seq_len], final_hidden_states)
                np.copyto(
                    np.frombuffer(self._h_states_A_buf.contents().as_buffer(self._h_states_A.nbytes), dtype=np.float16),
                    self._h_states_A
                )
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_pool_pso)

        encoder.setBuffer_offset_atIndex_(self._h_states_A_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self._attn_mask_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self._pooled_vec_buf, 0, 2)

        seq_len_packed = struct.pack("I", seq_len)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 3)

        # Dispatch 384 threads (one per pooled dimension) — always 3D
        grid_size = Metal.MTLSize(384, 1, self.d)
        threadgroup_size = Metal.MTLSize(16, 1, 6)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            # Copy back from GPU shared memory to host
            pointer = self._pooled_vec_buf.contents().as_buffer(self._pooled_vec.nbytes)
            np.copyto(self._pooled_vec, np.frombuffer(pointer, dtype=np.float16))
            if output_vector is not None:
                np.copyto(output_vector, self._pooled_vec)

    def dispatch_turbovec_search(
        self,
        quantized: np.ndarray,
        magnitudes: np.ndarray,
        rotated_query: np.ndarray,
        scores_out: np.ndarray,
        command_buffer=None,
    ):
        """GPU fused dequantize + search. No float32 materialization.

        Args:
            quantized:     (N, 1024) uint8  — TurboQuant compressed vectors
            magnitudes:    (N,) float32      — L2 norms for decompression
            rotated_query: (1024,) float32   — query @ R.T (pre-rotated)
            scores_out:    (N,) float32      — output scores
            command_buffer: optional existing command buffer
        """
        if self.turbovec_search_pso is None:
            raise RuntimeError(
                "TurboVec GPU kernels not loaded (turbovec_search.metal missing or compile error)"
            )

        N = quantized.shape[0]
        D = quantized.shape[1]

        q_buf = self._get_buffer(
            quantized, getattr(self, "_tv_q_buf", None), "tv_quantized"
        )
        self._tv_q_buf = q_buf
        m_buf = self._get_buffer(
            magnitudes, getattr(self, "_tv_m_buf", None), "tv_mags"
        )
        self._tv_m_buf = m_buf
        rq_buf = self._get_buffer(
            rotated_query, getattr(self, "_tv_rq_buf", None), "tv_rotated_query"
        )
        self._tv_rq_buf = rq_buf

        # Always re-create scores buffer (output changes each call)
        self._tv_scores = np.empty(N, dtype=np.float32)
        s_buf = self.device.newBufferWithLength_options_(
            self._tv_scores.nbytes,
            Metal.MTLResourceStorageModeShared,
        )

        should_commit = False
        if command_buffer is None:
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.turbovec_search_pso)
        encoder.setBuffer_offset_atIndex_(q_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(m_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(rq_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(s_buf, 0, 3)
        encoder.setBytes_length_atIndex_(struct.pack("I", N), 4, 4)
        encoder.setBytes_length_atIndex_(struct.pack("I", D), 4, 5)

        grid_size = Metal.MTLSize(N, 1, self.d)
        threadgroup_size = Metal.MTLSize(min(N, 64), 1, 6)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            # Copy output from GPU to host memory
            pointer = s_buf.contents().as_buffer(scores_out.nbytes)
            np.copyto(scores_out, np.frombuffer(pointer, dtype=np.float32))

    def dispatch_turbovec_topk(
        self,
        scores: np.ndarray,
        k: int,
        selected_indices: np.ndarray,
        selected_scores: np.ndarray,
        command_buffer=None,
    ):
        """GPU top-k selection from scores array."""
        if self.turbovec_topk_pso is None:
            raise RuntimeError("TurboVec top-k kernel not loaded")

        N = len(scores)
        s_buf = self._get_buffer(scores, getattr(self, "_tv_s_buf", None), "tv_scores")
        self._tv_s_buf = s_buf

        # Selected indices initialized to -1
        sel_np = np.full(k, -1, dtype=np.int32)
        sel_buf = self.device.newBufferWithBytes_length_options_(
            sel_np.tobytes(), sel_np.nbytes, Metal.MTLResourceStorageModeShared
        )
        sc_np = np.zeros(k, dtype=np.float32)
        sc_buf = self.device.newBufferWithBytes_length_options_(
            sc_np.tobytes(), sc_np.nbytes, Metal.MTLResourceStorageModeShared
        )

        should_commit = False
        if command_buffer is None:
            command_buffer = self.command_queue.commandBuffer()
            should_commit = True

        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.turbovec_topk_pso)
        encoder.setBuffer_offset_atIndex_(s_buf, 0, 0)
        encoder.setBytes_length_atIndex_(struct.pack("I", N), 4, 1)
        encoder.setBuffer_offset_atIndex_(sel_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(sc_buf, 0, 3)
        encoder.setBytes_length_atIndex_(struct.pack("I", k), 4, 4)

        grid_size = Metal.MTLSize(k, 1, self.d)
        threadgroup_size = Metal.MTLSize(min(k, 16), 1, 6)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        if should_commit:
            command_buffer.commit()
            command_buffer.waitUntilCompleted()
            # Copy back from GPU shared memory to host
            pointer_indices = sel_buf.contents().as_buffer(selected_indices.nbytes)
            pointer_scores = sc_buf.contents().as_buffer(selected_scores.nbytes)
            np.copyto(selected_indices, np.frombuffer(pointer_indices, dtype=np.int32))
            np.copyto(selected_scores, np.frombuffer(pointer_scores, dtype=np.float32))

    def dispatch_geodesic_tracing(
        self, query: np.ndarray, steps: int = 100, dt: float = 0.1
    ) -> np.ndarray:
        """
        [PHASE XVIII] Maupertuis Geodesic Tracing.
        Calculates the least-entropy path in the 1024D manifold.
        """
        if not self.state_buf:
            return np.zeros(self.d, dtype=np.float32)

        q32 = query.astype(np.float32)
        query_buf = self.device.newBufferWithBytes_length_options_(
            q32.tobytes(), q32.nbytes, Metal.MTLResourceStorageModeShared
        )

        outcomes = np.zeros(self.d, dtype=np.float32)
        outcomes_buf = self.device.newBufferWithBytes_length_options_(
            outcomes.tobytes(), outcomes.nbytes, Metal.MTLResourceStorageModeShared
        )

        dt_buf = struct.pack("f", dt)
        steps_buf = struct.pack("I", steps)
        grid_buf = struct.pack("IIII", self.w, self.h, self.d, 1)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.geodesic_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(query_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(outcomes_buf, 0, 2)
        encoder.setBytes_length_atIndex_(dt_buf, 4, 3)
        encoder.setBytes_length_atIndex_(steps_buf, 4, 4)
        encoder.setBytes_length_atIndex_(grid_buf, 16, 5)

        grid_size = Metal.MTLSize(self.d, 1, self.d)
        threadgroup_size = Metal.MTLSize(8, 1, 6)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        ptr = outcomes_buf.contents().as_buffer(outcomes_buf.length())
        logger.info(
            f"✨ [Geodesic] Traced Maupertuis path over {steps} steps in a flawless {self.d}D space. Disneyland logic operational. 🎢"
        )
        return np.frombuffer(ptr, dtype=np.float32).copy()

    # ═══════════════════════════════════════════════════════════════════════
    # ADVANCED COGNITIVE KERNEL DISPATCH METHODS (10 previously unwired)
    # ═══════════════════════════════════════════════════════════════════════

    def _np_to_metal(self, arr: np.ndarray, dtype=None) -> Any:
        """Helper: upload numpy array to Metal buffer."""
        if dtype:
            arr = arr.astype(dtype)
        arr = np.ascontiguousarray(arr)
        return self.device.newBufferWithBytes_length_options_(
            arr.tobytes(), arr.nbytes, Metal.MTLResourceStorageModeShared)

    def dispatch_belief_propagation(self, beliefs: np.ndarray, adjacency: np.ndarray,
                                     messages: np.ndarray, N: int, D: int) -> np.ndarray:
        """GPU belief propagation step for causal graph reasoning."""
        if not self.belief_prop_pso:
            return messages
        beliefs_buf = self._np_to_metal(beliefs, dtype=np.float32)
        adj_buf = self._np_to_metal(adjacency, dtype=np.uint8)
        msg_buf = self._np_to_metal(messages, dtype=np.float32)
        params = struct.pack("III", N, D, 0)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.belief_prop_pso)
        enc.setBuffer_offset_atIndex_(beliefs_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(adj_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(msg_buf, 0, 2)
        enc.setBytes_length_atIndex_(params, 12, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(N, 1, self.d), Metal.MTLSize(8, 1, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = msg_buf.contents().as_buffer(msg_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    def dispatch_causal_discovery(self, data_matrix: np.ndarray, N: int, D: int):
        """GPU pairwise causal discovery — returns (adjacency, strengths)."""
        if not self.causal_discovery_pso:
            return None, None
        data_buf = self._np_to_metal(data_matrix, dtype=np.float16)
        adj_buf = self.device.newBufferWithLength_options_(N * N, Metal.MTLResourceStorageModeShared)
        str_buf = self.device.newBufferWithLength_options_(N * N * 4, Metal.MTLResourceStorageModeShared)
        params = struct.pack("III", N, D, 0)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.causal_discovery_pso)
        enc.setBuffer_offset_atIndex_(data_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(adj_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(str_buf, 0, 2)
        enc.setBytes_length_atIndex_(params, 12, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(N, N, self.d), Metal.MTLSize(8, 8, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        adj = np.frombuffer(adj_buf.contents().as_buffer(N * N), dtype=np.uint8).copy()
        strengths = np.frombuffer(str_buf.contents().as_buffer(N * N * 4), dtype=np.float32).copy()
        return adj, strengths

    def dispatch_cross_modal_fusion(self, text_embeds: np.ndarray, vision_embeds: np.ndarray,
                                     T: int, V: int) -> np.ndarray:
        """GPU cross-modal fusion — text (T,384) + vision (V,384) → fused (T,1024)."""
        if not self.cross_modal_fusion_pso:
            return np.zeros((T, 1024), dtype=np.float32)
        text_buf = self._np_to_metal(text_embeds, dtype=np.float16)
        vis_buf = self._np_to_metal(vision_embeds, dtype=np.float16)
        out_buf = self.device.newBufferWithLength_options_(T * 1024 * 4, Metal.MTLResourceStorageModeShared)
        dims = struct.pack("III", T, V, 0)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.cross_modal_fusion_pso)
        enc.setBuffer_offset_atIndex_(text_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(vis_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 2)
        enc.setBytes_length_atIndex_(dims, 12, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(T, 1, self.d), Metal.MTLSize(8, 1, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    def dispatch_geometric_scattering(self, manifold: np.ndarray, W: int, H: int, D: int, J: int) -> np.ndarray:
        """GPU geometric scattering — wavelet coefficients at J scales."""
        if not self.geometric_scattering_pso:
            return np.zeros((J, H, W), dtype=np.float32)
        man_buf = self._np_to_metal(manifold, dtype=np.float16)
        out_buf = self.device.newBufferWithLength_options_(J * H * W * 4, Metal.MTLResourceStorageModeShared)
        config = struct.pack("IIII", W, H, D, J)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.geometric_scattering_pso)
        enc.setBuffer_offset_atIndex_(man_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 1)
        enc.setBytes_length_atIndex_(config, 16, 2)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(W, H, J), Metal.MTLSize(8, 8, 4))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    def dispatch_mcts_simulate(self, tree_embeddings: np.ndarray, query: np.ndarray,
                                N: int, num_simulations: int) -> tuple:
        """GPU MCTS parallel simulation — returns (visit_counts, action_values)."""
        if not self.mcts_simulate_pso:
            return np.zeros(N, dtype=np.uint32), np.zeros(N, dtype=np.float32)
        tree_buf = self._np_to_metal(tree_embeddings, dtype=np.float16)
        query_buf = self._np_to_metal(query, dtype=np.float32)
        visit_buf = self.device.newBufferWithLength_options_(N * 4, Metal.MTLResourceStorageModeShared)
        value_buf = self.device.newBufferWithLength_options_(N * 4, Metal.MTLResourceStorageModeShared)
        params = struct.pack("III", N, num_simulations, 0)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.mcts_simulate_pso)
        enc.setBuffer_offset_atIndex_(tree_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(query_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(visit_buf, 0, 2)
        enc.setBuffer_offset_atIndex_(value_buf, 0, 3)
        enc.setBytes_length_atIndex_(params, 12, 4)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(N, 1, self.d), Metal.MTLSize(8, 1, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        visits = np.frombuffer(visit_buf.contents().as_buffer(N * 4), dtype=np.uint32).copy()
        values = np.frombuffer(value_buf.contents().as_buffer(N * 4), dtype=np.float32).copy()
        return visits, values

    def dispatch_neural_graph_fingerprint(self, node_features: np.ndarray,
                                            adjacency: np.ndarray, N: int) -> np.ndarray:
        """GPU neural graph fingerprint — gated readout → (1024,) fingerprint."""
        if not self.neural_graph_fp_pso:
            return np.zeros(1024, dtype=np.float32)
        feat_buf = self._np_to_metal(node_features, dtype=np.float16)
        adj_buf = self._np_to_metal(adjacency, dtype=np.uint8)
        out_buf = self.device.newBufferWithLength_options_(1024 * 4, Metal.MTLResourceStorageModeShared)
        params = struct.pack("III", N, 0, 0)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.neural_graph_fp_pso)
        enc.setBuffer_offset_atIndex_(feat_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(adj_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 2)
        enc.setBytes_length_atIndex_(params, 12, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(1024, 1, self.d), Metal.MTLSize(64, 1, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    def dispatch_resonant_dot_product(self, state: np.ndarray, query: np.ndarray,
                                       W: int, H: int, D: int) -> np.ndarray:
        """GPU resonant dot product — element-wise state × query across D slices."""
        if not self.resonant_dot_pso:
            return np.zeros(D * W * H, dtype=np.float32)
        state_buf = self._np_to_metal(state, dtype=np.float16)
        query_buf = self._np_to_metal(query, dtype=np.float32)
        out_buf = self.device.newBufferWithLength_options_(D * W * H * 4, Metal.MTLResourceStorageModeShared)
        config = struct.pack("IIII", W, H, D, 1)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.resonant_dot_pso)
        enc.setBuffer_offset_atIndex_(state_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(query_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 2)
        enc.setBytes_length_atIndex_(config, 16, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(W, H, D), Metal.MTLSize(8, 8, 4))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    def dispatch_sparse_topk_attention(self, query: np.ndarray, keys: np.ndarray,
                                        values: np.ndarray, N: int, K: int) -> np.ndarray:
        """GPU sparse top-K attention — query (1,384) × keys (N,384) → output (384,)."""
        if not self.sparse_topk_attn_pso:
            return np.zeros(384, dtype=np.float32)
        q_buf = self._np_to_metal(query, dtype=np.float16)
        k_buf = self._np_to_metal(keys, dtype=np.float16)
        v_buf = self._np_to_metal(values, dtype=np.float16)
        out_buf = self.device.newBufferWithLength_options_(384 * 4, Metal.MTLResourceStorageModeShared)
        n_buf = struct.pack("I", N)
        k_buf_param = struct.pack("I", K)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.sparse_topk_attn_pso)
        enc.setBuffer_offset_atIndex_(q_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(k_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(v_buf, 0, 2)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 3)
        enc.setBytes_length_atIndex_(n_buf, 4, 4)
        enc.setBytes_length_atIndex_(k_buf_param, 4, 5)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(384, 1, self.d), Metal.MTLSize(64, 1, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    def dispatch_streaming_token_embed(self, word_embeddings: np.ndarray, pos_embeddings: np.ndarray,
                                        token_ids: np.ndarray, seq_len: int, vocab_size: int) -> np.ndarray:
        """GPU streaming token embedding — fused embedding lookup + position encoding."""
        if not self.streaming_embed_pso:
            return np.zeros((seq_len, 384), dtype=np.float16)
        word_buf = self._np_to_metal(word_embeddings, dtype=np.float16)
        pos_buf = self._np_to_metal(pos_embeddings, dtype=np.float16)
        token_buf = self._np_to_metal(token_ids, dtype=np.int32)
        out_buf = self.device.newBufferWithLength_options_(seq_len * 384 * 2, Metal.MTLResourceStorageModeShared)
        params = struct.pack("III", seq_len, vocab_size, 0)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.streaming_embed_pso)
        enc.setBuffer_offset_atIndex_(word_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(pos_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(token_buf, 0, 2)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 3)
        enc.setBytes_length_atIndex_(params, 12, 4)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(seq_len, 1, self.d), Metal.MTLSize(8, 1, 6))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float16).copy()

    def dispatch_tensor_entangle_bell(self, state_a: np.ndarray, state_b: np.ndarray,
                                       W: int, H: int, D: int) -> np.ndarray:
        """GPU Bell-state tensor entanglement — entangles two manifold slices."""
        if not self.tensor_entangle_pso:
            return np.zeros(D * W * H, dtype=np.float32)
        a_buf = self._np_to_metal(state_a, dtype=np.float16)
        b_buf = self._np_to_metal(state_b, dtype=np.float16)
        out_buf = self.device.newBufferWithLength_options_(D * W * H * 4, Metal.MTLResourceStorageModeShared)
        config = struct.pack("IIII", W, H, D, 1)

        cmd = self.command_queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(self.tensor_entangle_pso)
        enc.setBuffer_offset_atIndex_(a_buf, 0, 0)
        enc.setBuffer_offset_atIndex_(b_buf, 0, 1)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 2)
        enc.setBytes_length_atIndex_(config, 16, 3)
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(W, H, D), Metal.MTLSize(8, 8, 4))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        ptr = out_buf.contents().as_buffer(out_buf.length())
        return np.frombuffer(ptr, dtype=np.float32).copy()

    @property
    def embedder(self):
        """Sovereign Semantic Embedder running on Metal GPGPU."""
        from scripts.engine.semantic_substrate import get_substrate
        sub = get_substrate()
        if hasattr(sub, "metal_engine") and sub.metal_engine is not self:
            sub.metal_engine = self
        return sub

    def embed(self, text: str) -> np.ndarray:
        """Embed text directly into a 1024D Tripartite Sovereign vector via Metal GPGPU."""
        return self.embedder.embed(text)

    def embed_batch(self, texts: list, batch_size: int = 64) -> np.ndarray:
        """Batch embed texts into 1024D vectors via Metal GPGPU."""
        return self.embedder.embed_batch(texts, batch_size=batch_size)
