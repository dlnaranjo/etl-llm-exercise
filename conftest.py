import os
import sys

# Garantiza que la raíz del proyecto esté en sys.path al correr pytest.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
