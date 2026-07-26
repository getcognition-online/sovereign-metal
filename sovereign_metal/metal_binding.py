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

import Metal
import numpy as np
import objc

logger = logging.getLogger(__name__)

# [PHASE 3.0] Enhanced subsystems imported lazily for zero-overhead when unused
_enhanced_loaded = False


def _ensure_enhanced() -> bool:
    """Lazy-load the enhanced subsystem module."""
    global _enhanced_loaded
    if _enhanced_loaded:
        return True
    try:
        from scripts.engine.substrate.metal_enhanced import (
            AsyncPipeline,
            BeliefPropagator,
            BufferPool,
            CausalDiscoveryEngine,
            CrossModalFusionEngine,
            GeometricScatteringEngine,
            GraphFingerprinter,
            MCTSSimulator,
            SparseAttentionEngine,
            StreamingEmbedEngine,
            TensorEntangler,
            ZNormEngine,
            _init_enhanced_subsystems,
        )

        _enhanced_loaded = True
        return True
    except ImportError as e:
        logger.debug(f"[Metal] Enhanced subsystems not available: {e}")
        return False
    except Exception as e:
        logger.debug(f"[Metal] Enhanced subsystem init error: {e}")
        return False


def autorelease(func):
    def wrapper(*args, **kwargs):
        with objc.autorelease_pool():
            return func(*args, **kwargs)

    return wrapper


class MetalEngine:
    def __init__(self, kernel_path: Optional[str] = None):
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("Metal is not supported on this device.")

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

    def _load_enhanced_kernels(self, path: str):
        """Load the Phase 3.0 enhanced kernel suite (cross-modal, MCTS, belief prop, etc.)."""
        try:
            with open(path, "r") as f:
                source = f.read()
            options = Metal.MTLCompileOptions.alloc().init()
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

        if not _ensure_enhanced():
            logger.warning(
                "[Metal] Enhanced subsystems unavailable (import failed). "
                "CPU fallbacks will be used."
            )
            return False

        try:
            from scripts.engine.substrate.metal_enhanced import (
                _init_enhanced_subsystems,
            )

            _init_enhanced_subsystems(self)
            self._enhanced_subsystems_ready = True
            logger.info(
                "[Metal] Phase 3.0 enhanced subsystems online: "
                "BufferPool, AsyncPipeline, CrossModalFusion, "
                "MCTS, CausalDiscovery, TensorEntangler, BeliefPropagation"
            )
            return True
        except Exception as e:
            logger.warning(f"[Metal] Enhanced subsystem init failed: {e}")
            return False

    def sync_barrier(self):
        """[HARDENING] Mandatory synchronous barrier for process termination/SSD commits."""
        if hasattr(self, "_last_command_buffer") and self._last_command_buffer:
            self._last_command_buffer.waitUntilCompleted()

    def _load_kernels(self, path: str):
        with open(path, "r") as f:
            source = f.read()

        options = Metal.MTLCompileOptions.alloc().init()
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
        self.fabric_pso = make_pso("fabric_clean_audit")
        self.symmetry_pso = make_pso("enforce_tensor_symmetry")
        self.div_free_pso = make_pso("divergence_free_relaxation")
        self.tfrag_pso = make_pso("tfrag_resonance")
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
        self.trans_ffn2_pso = make_pso("transformer_ffn_layer2")
        self.trans_pool_pso = make_pso("transformer_mean_pooling")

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

    def _should_upload(self, key: str, data: np.ndarray) -> bool:
        """Always return True — _get_buffer already checks for same-object skip."""
        return True

    def sync_to_gpu(
        self,
        states: np.ndarray,
        velocity: np.ndarray,
        rho: Optional[np.ndarray] = None,
        SEM: Optional[np.ndarray] = None,
        Z_norms: Optional[np.ndarray] = None,
        node_windings: Optional[np.ndarray] = None,
        force: bool = False,
    ):
        """Upload host state to Metal buffers with dirty-check bypass."""
        if force or self._should_upload("states", states):
            self.state_buf = self._get_buffer(states, self.state_buf, "states")

        if velocity is not None:
            if force or self._should_upload("velocity", velocity):
                self.vel_buf = self._get_buffer(velocity, self.vel_buf, "velocity")

        if rho is not None:
            if force or self._should_upload("rho", rho):
                self.rho_buf = self._get_buffer(rho, self.rho_buf, "rho")

        # [SOVEREIGN OPTIMIZATION] SEM and Z_norms are CPU-only memmaps and not uploaded to the GPU to save memory.
        # if SEM is not None:
        #     if force or self._should_upload("sem", SEM):
        #         self.sem_buf = self._get_buffer(SEM, self.sem_buf, "sem")
        #
        # if Z_norms is not None:
        #     if force or self._should_upload("znorms", Z_norms):
        #         self.znorms_buf = self._get_buffer(Z_norms, self.znorms_buf, "znorms")

        if node_windings is not None:
            if force or self._should_upload("windings", node_windings):
                self.windings_buf = self._get_buffer(
                    node_windings, self.windings_buf, "windings"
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
        SEM: Optional[np.ndarray] = None,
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
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(16, 16, 1)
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
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(16, 16, 1)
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
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(16, 16, 1)
        )

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        # 2. Read back stability flag
        ptr = flag_buf.contents().as_buffer(4)
        return bool(np.frombuffer(ptr, dtype=np.uint32)[0])

    def dispatch_viterbi_routing(
        self, query: np.ndarray, current_winding: np.ndarray
    ) -> np.ndarray:
        """[FORWARD-FORWARD] GSPNN Routing: Viterbi Pathfinding + TFrag Alignment.
        Returns (D, H, W) — 3D per-depth resonance volume.
        """
        if not self.state_buf or not self.windings_buf:
            return np.zeros((self.d, self.h, self.w), dtype=np.float32)

        n_outcomes = self.d * self.h * self.w
        q16 = query.astype(np.float16)
        query_buf = self.device.newBufferWithBytes_length_options_(
            q16.tobytes(), q16.nbytes, Metal.MTLResourceStorageModeShared
        )

        outcomes = np.zeros(n_outcomes, dtype=np.float32)
        outcomes_buf = self.device.newBufferWithBytes_length_options_(
            outcomes.tobytes(), outcomes.nbytes, Metal.MTLResourceStorageModeShared
        )

        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)
        winding_val = struct.pack(
            "ii", int(current_winding[0]), int(current_winding[1])
        )

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.viterbi_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(query_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.windings_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(outcomes_buf, 0, 3)
        encoder.setBytes_length_atIndex_(config_buf, 16, 4)
        encoder.setBytes_length_atIndex_(winding_val, 8, 5)

        # 3D grid: (W, H, D) — Intel Iris Plus 645 supports 1024 threads/threadgroup
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, 16)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        ptr = outcomes_buf.contents().as_buffer(outcomes.nbytes)
        return np.frombuffer(ptr, dtype=np.float32).copy().reshape(self.d, self.h, self.w)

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

        # [V26.4] TorusConfig Struct: uint3 grid_shape, uint3 masks
        config_buf = struct.pack(
            "IIIIII", self.w, self.h, self.d, self.w - 1, self.h - 1, self.d - 1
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

            # [BAR-METAL] Parallelize over (W, H, D)
            tg_w = min(self.w, 8)
            tg_h = min(self.h, 8)
            tg_d = min(self.d, 8) if self.d >= 8 else 1

            threadgroup_size = Metal.MTLSize(tg_w, tg_h, tg_d)
            grid_size = Metal.MTLSize(
                (self.w + tg_w - 1) // tg_w,
                (self.h + tg_h - 1) // tg_h,
                (self.d + tg_d - 1) // tg_d,
            )

            encoder.dispatchThreadgroups_threadsPerThreadgroup_(
                grid_size, threadgroup_size
            )
            encoder.endEncoding()
            command_buffer.commit()

            # [HARDENING] Wait for completion to let WindowServer & mouse compositor breathe
            if throttle or i == steps - 1:
                command_buffer.waitUntilCompleted()
                if throttle:
                    import time
                    time.sleep(0.001)  # Yield CPU/GPU scheduler slice to WindowServer UI compositor
                if hasattr(self, "telemetry_pso") and self.telemetry_pso:
                    telemetry_payload = self.dispatch_telemetry_capture()
                    logger.debug(f"[Crystallization Audit] {telemetry_payload}")

            self._last_command_buffer = command_buffer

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
        grid_size = Metal.MTLSize(1, 1, 1)
        threadgroup_size = Metal.MTLSize(1024, 1, 1) if self.device.maxThreadsPerThreadgroup().width >= 1024 else Metal.MTLSize(512, 1, 1)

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

        grid_buf = struct.pack("II", self.w, self.h)
        encoder.setBytes_length_atIndex_(grid_buf, len(grid_buf), 2)
        encoder.setBytes_length_atIndex_(struct.pack("I", self.d), 4, 3)

        # Grid size matches the reduced output space
        grid_size = Metal.MTLSizeMake(res_w, res_h, self.d)
        threadgroup_size = Metal.MTLSizeMake(16, 16, 1)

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

        grid_buf = struct.pack("II", self.w, self.h)
        encoder.setBytes_length_atIndex_(grid_buf, len(grid_buf), 2)
        encoder.setBytes_length_atIndex_(struct.pack("I", self.d), 4, 3)

        grid_size = Metal.MTLSizeMake(res_w, res_h, self.d)
        threadgroup_size = Metal.MTLSizeMake(16, 16, 1)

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

            res_w = (self.w + 31) // 32
            res_h = (self.h + 31) // 32
            grid_size = Metal.MTLSizeMake(res_w, res_h, self.d)
            threadgroup_size = Metal.MTLSizeMake(16, 16, 1)

            encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
            encoder.endEncoding()
            command_buffer.commit()
            command_buffer.waitUntilCompleted()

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
        dim_buf = struct.pack("I", self.d)
        grid_buf = struct.pack("II", self.w, self.h)

        # [P3 FIX] Allocate float32 accumulation buffer if not present or wrong size
        total_elements = self.d * self.h * self.w
        accum_size = total_elements * 4  # float32
        if self.vel_accum_buf is None or self.vel_accum_buf.length() != accum_size:
            self.vel_accum_buf = self.device.newBufferWithLength_options_(
                accum_size, Metal.MTLResourceStorageModeShared
            )
            # Zero-initialize the accumulation buffer
            import ctypes
            ctypes.memset(self.vel_accum_buf.contents(), 0, accum_size)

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
        encoder.setBytes_length_atIndex_(dim_buf, 4, 7)
        encoder.setBytes_length_atIndex_(grid_buf, 8, 8)
        encoder.setBuffer_offset_atIndex_(self.vel_accum_buf, 0, 9)  # [P3] Accumulator

        # Threadgrid: (num_edges, dimensions)
        threadgroup_size = Metal.MTLSize(16, 16, 1)
        grid_size = Metal.MTLSize((len(sources) + 15) // 16, (self.d + 15) // 16, 1)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        # [P3 FIX] Dispatch companion kernel to flush accumulator into velocity
        if self.causal_apply_pso is not None:
            encoder2 = command_buffer.computeCommandEncoder()
            encoder2.setComputePipelineState_(self.causal_apply_pso)
            encoder2.setBuffer_offset_atIndex_(self.vel_buf, 0, 0)
            encoder2.setBuffer_offset_atIndex_(self.vel_accum_buf, 0, 1)
            total_buf = struct.pack("I", total_elements)
            encoder2.setBytes_length_atIndex_(total_buf, 4, 2)

            apply_grid = Metal.MTLSize(total_elements, 1, 1)
            apply_tg = Metal.MTLSize(min(256, total_elements), 1, 1)
            encoder2.dispatchThreads_threadsPerThreadgroup_(apply_grid, apply_tg)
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
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, 16)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        ptr = outcomes_buf.contents().as_buffer(size)
        return np.frombuffer(ptr, dtype=np.float32).reshape(self.d, self.h, self.w)

    def dispatch_tfrag_resonance(
        self, query: np.ndarray, current_winding: np.ndarray
    ) -> np.ndarray:
        """[TFRAG 2D] Full-depth topological resonance: dot(S[:, h, w], Q) * Traceability.
        
        The substrate kernel `tfrag_resonance` uses uint2 gid and loops over D internally,
        returning a single score per (h, w) cell. Dispatches (W, H) = 524K threads.
        
        Returns:
            (H, W) float32 array — one resonance score per cell (D already reduced on GPU).
        """
        if not self.state_buf or not self.windings_buf:
            return np.zeros((self.h, self.w), dtype=np.float32)

        q32 = query.astype(np.float32)
        query_buf = self.device.newBufferWithBytes_length_options_(
            q32.tobytes(), q32.nbytes, Metal.MTLResourceStorageModeShared
        )

        n_outcomes_3d = self.d * self.h * self.w
        size_3d = n_outcomes_3d * 2  # half-16 TurboQuant
        if not hasattr(self, "_tfrag_outcomes_buf") or self._tfrag_outcomes_buf.length() != size_3d:
            self._tfrag_outcomes_buf = self.device.newBufferWithLength_options_(
                size_3d, Metal.MTLResourceStorageModeShared
            )
        outcomes_buf = self._tfrag_outcomes_buf

        # Allocate 2D reduction buffer (H, W) in half-16
        n_outcomes_2d = self.h * self.w
        size_2d = n_outcomes_2d * 2
        if not hasattr(self, "_tfrag_reduced_buf") or self._tfrag_reduced_buf.length() != size_2d:
            self._tfrag_reduced_buf = self.device.newBufferWithLength_options_(
                size_2d, Metal.MTLResourceStorageModeShared
            )
        reduced_buf = self._tfrag_reduced_buf

        config_buf = struct.pack("IIII", self.w, self.h, self.d, 1)
        winding_val = struct.pack(
            "ii", int(current_winding[0]), int(current_winding[1])
        )

        command_buffer = self.command_queue.commandBuffer()
        
        # 1. 3D Compute Pass
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.tfrag_pso)
        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(query_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.windings_buf, 0, 2)
        encoder.setBuffer_offset_atIndex_(outcomes_buf, 0, 3)
        encoder.setBytes_length_atIndex_(config_buf, 16, 4)
        encoder.setBytes_length_atIndex_(winding_val, 8, 5)

        grid_size_3d = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size_3d = (
            Metal.MTLSize(8, 8, 8) if self.d >= 8 else Metal.MTLSize(16, 16, 1)
        )
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size_3d, threadgroup_size_3d)
        encoder.endEncoding()

        # 2. 2D Reduction Pass (Top-K GPU preparation)
        encoder2 = command_buffer.computeCommandEncoder()
        encoder2.setComputePipelineState_(self.tfrag_reduce_pso)
        encoder2.setBuffer_offset_atIndex_(outcomes_buf, 0, 0)
        encoder2.setBuffer_offset_atIndex_(reduced_buf, 0, 1)
        encoder2.setBytes_length_atIndex_(config_buf, 16, 2)

        grid_size_2d = Metal.MTLSize(self.w, self.h, 1)
        threadgroup_size_2d = Metal.MTLSize(16, 16, 1)
        encoder2.dispatchThreads_threadsPerThreadgroup_(grid_size_2d, threadgroup_size_2d)
        encoder2.endEncoding()

        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        # Return the 2D reduced buffer in float16, expanding to float32 for Python
        ptr = reduced_buf.contents().as_buffer(size_2d)
        return np.frombuffer(ptr, dtype=np.float16).astype(np.float32).copy().reshape(self.h, self.w)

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
        threadgroup_size = Metal.MTLSize(32, 8, 1)
        grid_size = Metal.MTLSize((n_vectors + 31) // 32, (self.d + 7) // 8, 1)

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

        # 3D grid: (W, H, D) — Intel Iris Plus 645 supports 1024 threads/threadgroup
        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, 16)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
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
        if self.gss_weights_buf is None or self.gss_weights_buf.length() < weight_size:
            self.gss_weights_buf = self.device.newBufferWithLength_options_(
                weight_size, Metal.MTLResourceStorageModeShared
            )

        params_buf = struct.pack("fff", alpha, beta, gamma)
        grid_buf = struct.pack("II", self.w, self.h)
        dim_buf = struct.pack("I", self.d)

        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.gss_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBuffer_offset_atIndex_(self.rho_buf, 0, 1)
        encoder.setBuffer_offset_atIndex_(self.gss_weights_buf, 0, 2)
        encoder.setBytes_length_atIndex_(params_buf, 12, 3)
        encoder.setBytes_length_atIndex_(grid_buf, 8, 4)
        encoder.setBytes_length_atIndex_(dim_buf, 4, 5)

        grid_size = Metal.MTLSize(self.w, self.h, self.d)
        threadgroup_size = Metal.MTLSize(8, 8, 16)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        command_buffer.commit()
        self._last_command_buffer = command_buffer
        return self.gss_weights_buf

    def dispatch_symmetry(self):
        """[SOVEREIGN] Enforces S = S^T symmetry across the 1024D tensor field (32x32 parallel)."""
        if not self.state_buf:
            return

        grid_buf = struct.pack("II", self.w, self.h)
        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.symmetry_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBytes_length_atIndex_(grid_buf, 8, 1)

        # Grid: (W, H, 1024) — Parallel symmetry enforcement
        grid_size = Metal.MTLSize(self.w, self.h, 1024)
        threadgroup_size = Metal.MTLSize(8, 8, 16)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()
        self._last_command_buffer = command_buffer

    def dispatch_divergence_free(self):
        """[SOVEREIGN] Minimizes tensor divergence via iterative relaxation (1024D parallel)."""
        if not self.state_buf:
            return

        grid_buf = struct.pack("II", self.w, self.h)
        command_buffer = self.command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.div_free_pso)

        encoder.setBuffer_offset_atIndex_(self.state_buf, 0, 0)
        encoder.setBytes_length_atIndex_(grid_buf, 8, 1)

        # Grid: (W, H, 1024) — Parallel divergence relaxation
        grid_size = Metal.MTLSize(self.w, self.h, 1024)
        threadgroup_size = Metal.MTLSize(8, 8, 16)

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

        grid_size = Metal.MTLSize(seq_len, 1, 1)
        threadgroup_size = Metal.MTLSize(min(seq_len, 64), 1, 1)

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

        # --- Stage 1: Multi-Head Self-Attention ---
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_attn_pso)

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
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.out.weight"], 0, 7
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.out.bias"], 0, 8
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.LayerNorm.weight"], 0, 9
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.attn.LayerNorm.bias"], 0, 10
        )
        encoder.setBuffer_offset_atIndex_(self._attn_mask_buf, 0, 11)
        encoder.setBuffer_offset_atIndex_(self._h_states_B_buf, 0, 12)

        seq_len_packed = struct.pack("I", seq_len)
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 13)

        grid_size = Metal.MTLSize(seq_len, 1, 1)
        threadgroup_size = Metal.MTLSize(min(seq_len, 64), 1, 1)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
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

        grid_size = Metal.MTLSize(1536, seq_len, 1)
        threadgroup_size = Metal.MTLSize(16, 16, 1)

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

        # --- Stage 3: FFN Layer 2 (out 384 projection + LayerNorm) ---
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self.trans_ffn2_pso)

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
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.ffn.LayerNorm.weight"], 0, 4
        )
        encoder.setBuffer_offset_atIndex_(
            weight_buffers[f"layer.{layer_idx}.ffn.LayerNorm.bias"], 0, 5
        )
        encoder.setBuffer_offset_atIndex_(
            self._h_states_A_buf, 0, 6
        )  # Writes back to A
        encoder.setBytes_length_atIndex_(seq_len_packed, 4, 7)

        grid_size = Metal.MTLSize(seq_len, 1, 1)
        threadgroup_size = Metal.MTLSize(min(seq_len, 64), 1, 1)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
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

        # Dispatch 384 threads (one per pooled dimension)
        grid_size = Metal.MTLSize(384, 1, 1)
        threadgroup_size = Metal.MTLSize(64, 1, 1)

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

        grid_size = Metal.MTLSize(N, 1, 1)
        threadgroup_size = Metal.MTLSize(min(N, 256), 1, 1)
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

        grid_size = Metal.MTLSize(k, 1, 1)
        threadgroup_size = Metal.MTLSize(min(k, 64), 1, 1)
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

        grid_size = Metal.MTLSize(self.d, 1, 1)
        threadgroup_size = Metal.MTLSize(32, 1, 1)

        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()
        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        ptr = outcomes_buf.contents().as_buffer(outcomes.nbytes)
        logger.info(
            f"✨ [Geodesic] Traced Maupertuis path over {steps} steps in a flawless {self.d}D space. Disneyland logic operational. 🎢"
        )
        return np.frombuffer(ptr, dtype=np.float32).copy()
