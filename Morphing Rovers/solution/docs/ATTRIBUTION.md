# Sources and credits

**Author:** Art Gashi.

**Challenge and data:** ESA's [SpOC 2 Morphing Rovers challenge](https://optimize.esa.int/challenge/spoc-2-morphing-rovers/About)
provides the simulator, fixed neural architecture, maps, mission coordinates
and example rover. Supplied notices are retained. Compatibility adjustments
concern file paths and rotation-angle types; movement and scoring rules are preserved.

**Reference ideas:** The [pinouche implementation](https://github.com/pinouche/morphing-rovers-esa)
informed explicit steering encoded in the permitted network, travel-time-based
form fitting and cooldown analysis. The final candidate was generated and
optimized in this project.

**Methods:** Differential Evolution, Adam, proportional feedback and dynamic
programming are established algorithms applied and evaluated for this challenge.

**Development support:** AI tools assisted implementation, experiments and
documentation. Reported results are supported by saved independent evaluations.
