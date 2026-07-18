import os
import sys
import numpy as np

# Add parent dir to path for local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sovereign_metal import MetalEngine

def main():
    import logging
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")
    print("🔱 [Sovereign-Metal] Initializing GPGPU Metal Engine...")
    
    # Initialize Engine (it will auto-locate kernels.metal in the package)
    engine = MetalEngine()
    
    # Define hyper-toroidal shape (D, H, W) - must be powers of 2 for bitwise masking
    # Using a 128 x 64 x 128 space for quick demonstration benchmark
    D, H, W = 128, 64, 128
    print(f"🔱 [Sovereign-Metal] Creating {D}x{H}x{W} continuous space...")
    
    # Generate a randomized initial state (e.g. soliton pulse seed)
    state = np.random.standard_normal((D, H, W)).astype(np.float32)
    velocity = np.zeros((D, H, W), dtype=np.float32)
    
    # Synchronize state onto GPGPU memory
    print("🔱 [Sovereign-Metal] Uploading space to GPU substrate (zero-copy memory-map)...")
    engine.sync_to_gpu(states=state, velocity=velocity)
    
    # Run advection solver steps (soliton advection)
    steps = 10
    dt = 0.05
    speed = 1.0
    damping = 0.97
    
    print(f"🔱 [Sovereign-Metal] Dispatching advection solver: {steps} steps (dt={dt}, damping={damping})...")
    
    # This will trigger dispatch_soliton, which calls dispatch_telemetry_capture() 
    # and prints live telemetry measurements on the GPU.
    engine.dispatch_soliton(
        steps=steps,
        dt=dt,
        speed=speed,
        damping=damping,
        kappa=0.15,
        throttle=True
    )
    
    # Download the modified state back to host RAM
    print("\n🔱 [Sovereign-Metal] Syncing updated state from GPU...")
    engine.sync_from_gpu(states=state, velocity=velocity)
    
    print(f" ├ Original mean : {state.mean():.6f}")
    # Show delta of values to verify changes
    print(f" └ State delta L2: {np.linalg.norm(state):.4f}")
    
    print("\n✅ Toroidal advection simulation completed successfully!")

if __name__ == "__main__":
    main()
