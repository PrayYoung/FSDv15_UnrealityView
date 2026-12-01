"""V2 entry point; immutable v1 outputs are never used as a destination."""
from pathlib import Path
from scripts.train_hybrid_flying import main

if __name__=='__main__':main(default_config=Path('configs/hybrid_p25_flying_v2.json'))
