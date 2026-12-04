# __init__.py

from . import utilities # Generally useful stuff
from . import progress # Progress bar for status tracking

# Sub-modules
from . import plot # Module-specific plotting utilities
from . import graph # Module-specific graph utilities
from . import optimization
from . import rust_bridge
from . import figures

style = {
    'rcparams': {
        'font.size': 11,
        'font.family': 'serif'
    },
    'save': {
        'bbox_inches': 'tight',
        'dpi': 300,
    },
}