import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import OUTPUT_RESULTS as RESULTS
from morphing_udp import udp, Rover
import json
candidate = udp.example()

offsets = [-0.1, -0.05, 0.0, 0.05, 0.1]

known_scores = {
    -0.1: 8.924592018127441,
    0.0: 7.9318928718566895,
    0.1: 8.400934219360352,
}
RESULTS.mkdir(parents=True, exist_ok=True)
score_file = RESULTS / "esa_example_steering_bias_scores.json"

if score_file.exists():
    content = score_file.read_text()

    if content.strip():
        saved_scores = json.loads(content)
        known_scores.update({
            float(offset): score
            for offset, score in saved_scores.items()
        })
best_offset = 0
best_score = known_scores[best_offset]
for offset in offsets:
    if offset in known_scores: 
        score = known_scores[offset]
    else:
        rover = Rover(candidate)

        rover.Control.output.bias[1] += offset
        trial_candidate = rover.chromosome
        score = udp.fitness(trial_candidate)[0]
        known_scores[offset] = score
        score_file.write_text(json.dumps(known_scores, indent=4))

    if score < best_score:
        best_score = score
        best_offset = offset    
        
    print("Offset: ", offset, "Score: ", score)

print("Best offset: ", float(best_offset), "Best Score: ", best_score)
