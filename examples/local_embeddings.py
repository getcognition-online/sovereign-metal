import os
import sys
import numpy as np

# Add parent dir to path for local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sovereign_metal import SemanticSubstrate

def main():
    # Resolve the model path to the platform sibling models folder
    sibling_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/onnx-all-MiniLM-L6-v2"))
    
    print("🔱 [Sovereign-Metal] Initializing local semantic encoder...")
    if not os.path.exists(sibling_model_path):
        print(f"❌ Could not find model directory at: {sibling_model_path}")
        print("Please ensure the models are extracted or downloaded.")
        return
        
    # Load substrate
    substrate = SemanticSubstrate(model_path=sibling_model_path)
    
    # Text samples to embed
    texts = [
        "Crystallization of a continuous causal thought.",
        "Zero-copy parallel reduction on local integrated GPUs.",
        "Hyper-toroidal continuous advection equations."
    ]
    
    for text in texts:
        print(f"\nEmbedding: '{text}'")
        vector = substrate.embed(text)
        print(f" ├ Dimension: {vector.shape}")
        print(f" ├ Data Type: {vector.dtype}")
        print(f" ├ L2 Norm  : {np.linalg.norm(vector):.4f}")
        print(f" └ First 5 values: {vector[:5]}")
        
    print("\n✅ Embeddings successfully generated.")

if __name__ == "__main__":
    main()
