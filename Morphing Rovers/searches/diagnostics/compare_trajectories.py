import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES, HIDDEN_RESULTS as RESULTS
import numpy as np
from morphing_udp import udp, Rover, Record, SCENARIO_POSITIONS, SAMPLE_RADIUS
import matplotlib.pyplot as plt

def describe_journey(recording, map_id, scenario_id,label):
    journey = recording[map_id][scenario_id]

    positions = np.column_stack((journey["x"], journey["y"]))
    target = SCENARIO_POSITIONS[map_id][scenario_id][2:4].numpy()

    distance_vectors = target - positions
    distances = np.linalg.norm(distance_vectors, axis=1)

    print(label,
          "| Scenario: ", scenario_id + 1,
          "| Closest distance: ", distances.min(),
          "| Final distance: ", distances[-1],
          "| Movement steps: ", len(distances) - 1,
          "| Reaches samples: ", bool(distances.min() <= SAMPLE_RADIUS) 
          )


baseline_file = BASELINES / "baseline_6_649377.npy"
# best_file = RESULTS / "best_hidden_bias_step_map_specific.npy"
baseline_candidate = np.load(baseline_file)
baseline_record = Record()
modified_record = Record()
rover1 = Rover(baseline_candidate)
rover2 = Rover(baseline_candidate)

bias_change = -0.00001
rover2.Control.lin4.bias[0] += bias_change

for i in range(3,5):
    result1 = udp.run_single_scenario(rover1, 3, i, baseline_record)
    result2 = udp.run_single_scenario(rover2, 3,i ,modified_record)
    describe_journey(baseline_record, 3, i, "Baseline")
    describe_journey(modified_record, 3, i, "Modified")


fig,axes = plt.subplots(2,2,figsize=(10,8))

for row, scenario in enumerate([3,4]):
    udp._plot_trajectory_of_single_scenario(
        3, scenario,axes[row,0] , baseline_record)
    udp._plot_trajectory_of_single_scenario(
        3, scenario, axes[row,1], modified_record)

    axes[row, 0].set_title(f"Scenario{scenario + 1}: baseline")
    axes[row, 1].set_title(f"Scenario{scenario + 1}: modified")

plt.tight_layout()
plt.show()