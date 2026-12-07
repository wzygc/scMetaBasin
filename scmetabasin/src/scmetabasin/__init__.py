"""
scMetaBasin
===========

Solution-landscape meta-basin consensus for
single-cell clustering with optional automatic K.
"""
from .clusterer import atomic_f1_ceiling, scMetaBasin
from .io import load_representations, load_representations_npz, save_representations_npz
__all__ = ['scMetaBasin', 'atomic_f1_ceiling', 'load_representations', 'load_representations_npz', 'save_representations_npz']
__version__ = '0.4.0'
