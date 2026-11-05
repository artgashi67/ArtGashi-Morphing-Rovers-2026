import sys
from pathlib import Path
# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES, MASK_RESULTS as RESULTS
import numpy as np

from morphing_udp import udp


baseline = np.load(BASELINES / "baseline_6_649377.npy")
modified = np.load(RESULTS / "mode1_scale_4_75.npy")

print ("BASELINE", flush = True)
baseline_score , baseline_record = udp.pretty(baseline)

print("MODIFIED MASK" ,flush = True)
modified_score , modified_record = udp.pretty(modified) 

