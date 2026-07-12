#!/usr/bin/python
#****************************************************************#
# ScriptName: python/llada/__init__.py
# Author: $SHTERM_REAL_USER@alibaba-inc.com
# Create Date: 2025-09-15 19:48
# Modify Author: $SHTERM_REAL_USER@alibaba-inc.com
# Modify Date: 2025-09-15 19:48
# Function: 
#***************************************************************#

__version__ = "0.1"


from .decoding.parallel_strategy import ThresholdParallelDecoder,CreditThresholdParallelDecoder,HierarchyDecoder

try:
    from .decoding.parallel_strategy import JointThresholdParallelDecoder
except ImportError:
    JointThresholdParallelDecoder = None

from .decoding.generate_uniform import DiffusionLLM, BlockWiseDiffusionLLM, VicinityCacheDiffusionLLM, BlockWiseDiffusionLLMWithSP, BlockDiffusionLLMAttnmask, BlockDiffusionLLM
from .decoding.generate_uniform import IterSmoothDiffusionLLM, IterSmoothWithVicinityCacheDiffusionLLM

try:
    from .decoding.generate_uniform import FlowBlockDiffusionLLM
except ImportError:
    FlowBlockDiffusionLLM = None

try:
    from .decoding.generate_uniform import JointThresholdBlockDiffusionLLM
except ImportError:
    JointThresholdBlockDiffusionLLM = None

from .decoding.serving import DiffusionLLMServing, SamplingParams

from .decoding.utils import BlockIteratorFactory, KVCacheFactory
