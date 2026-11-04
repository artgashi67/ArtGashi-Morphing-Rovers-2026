---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Single-bias diagnostic"
kind: "Sensitivity diagnostic"
scope: "Map 4, scenarios 4 and 5"
platform: "Local"
outcome: "Modified journeys deteriorated"
---

# 03 - Hidden-bias sensitivity

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Change
Subtract 0.00001 from lin4.bias[0].
Compare against the fixed baseline on Map 4, scenarios 4 and 5.

## Findings
- Scenario 4: both designs fail within 500 steps.
  Final distance increases from 264.65 to 610.60.
- Scenario 5: baseline collects the sample at step 399.
  Its final distance is 3.95, within the collection radius of 6.
- Modified scenario 5 never gets closer than 88.43 and
  finishes after 500 steps without collecting the sample.

## Interpretation
A tiny change to one hidden-layer bias can disrupt a successful
journey. The aggregate deterioration is concentrated in particular
scenarios rather than being uniform.

The measurements support time-limit failures in these modified
journeys. The trajectory image alone did not establish a boundary exit.

## Limitation
This tests one bias and one mutation. It does not show that all
hidden-bias optimisation is ineffective.

## Next Experiment
Test mutations to one output-layer parameter at a time.




## Connections
See [[Why small changes can cause large score changes]] for how changing one command changes future observations.

**Next:** [[04 - Single steering parameter]].
