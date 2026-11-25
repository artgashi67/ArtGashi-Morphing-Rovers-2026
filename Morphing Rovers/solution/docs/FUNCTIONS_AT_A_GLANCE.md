# Implementation guide

This guide describes what the final project's functions do and why they exist. Start with `run.py` to use the saved rover; read `campaign.py` to explain the main optimization algorithm. [PROJECT_OVERVIEW.md](../../PROJECT_OVERVIEW.md) connects the components into the whole project.

**Benchmark result:** mean fitness **2.071405**, **28/30** collections. Optimization and mask-fitting functions implement the method; evaluation and reporting functions reproduce or inspect its results.

## `run.py`: one entry point

| Function / command | Purpose |
|---|---|
| `main()` | Parses commands and selects the requested operation. It dispatches search commands with their original arguments, rather than consuming those arguments in the outer parser. |
| `print_check_summary(proof)` | Displays the measured fitness, collection count and verification status in a compact report. The `--json` option exposes the detailed record. |
| `show_saved_plots()` | Opens Matplotlib windows for the saved routes, masks and optimization progress. Running `run.py` without arguments verifies the saved result and calls this function. It does not simulate missions. |
| `check` | Validates the saved chromosome and verifies its saved scores, routes and independent repeat without running missions. |
| `evaluate` | Runs the actual native missions with a time budget and one checkpoint per completed case. |
| `plot` | Draws the saved trajectories and masks without rerunning the rover. |
| `campaign` | Starts or resumes Differential Evolution; a long search is intended for Kaggle. |
| `import` | Checks a downloaded campaign result and publishes its verified selected candidate without running new missions. |

## `controller.py`: valid chromosomes and explicit steering

| Function | Purpose |
|---|---|
| `validate_candidate(candidate)` | Checks length, finite values, official bounds and integer configuration codes. It also requires an exact decode/export round trip through the native `Rover`. |
| `build_feedback_candidate(source, a, b, c, bias)` | Retains the source masks and wires an explicit steering equation into native network weights. `a` controls current angle error; optional `b` and `c` use previous error and command, while the selected final family uses no recurrent contribution. |
| `check_feedback_formula(source)` | Compares actual native network outputs against the stated feedback equation on synthetic inputs. It verifies wiring without running rover journeys. |

## `evaluation.py`: native measurements and safe checkpoints

| Function / class | Purpose |
|---|---|
| `fingerprint(candidate)` | Hashes a consistent numerical representation of a chromosome so evaluations can be associated with the exact candidate. |
| `save_json(path, value)` | Converts supported NumPy/PyTorch values into JSON and writes a complete temporary file before replacement. |
| `replace_checkpoint(temporary, path)` | Replaces a checkpoint atomically and retries temporary file locks, avoiding partial result files. |
| `BudgetExpired` | Signals that a runtime budget has expired so progress can be saved. |
| `Budget.__init__(seconds)` | Sets a wall-clock budget for evaluation. |
| `Budget.check()` / `elapsed` | Raises the deadline exception when time is exhausted and exposes elapsed seconds. Checks during controller calls prevent one long mission from bypassing the limit. |
| `route_check(row, route)` | Reconstructs collection, remaining distance and official score from the trajectory. It checks the map boundary as well as distance to the sample. |
| `evaluate(candidate, folder, cases, budget)` | Runs missing native cases and reuses compatible completed ones. It checks candidate/runtime/data identity, records routes and writes a summary with both collection count and mean fitness. |

## `campaign.py`: Differential Evolution on actual journeys

**Objective:** jointly adjust masks and controller outputs, evaluating every candidate on all 30 missions. More collections take priority over a lower average score.

| Function / class | Purpose |
|---|---|
| `CloudBudget` | Sets a wall-clock limit for cloud optimization. `check()` enforces the limit and `elapsed` reports duration. |
| `file_sha256(path)` | Identifies exact file bytes, including source code and candidate files. |
| `read_json(path)` | Loads one stored JSON record. |
| `resolve_input(path)` | Resolves relative input paths from the project root rather than relying on the terminal's working directory. |
| `load_inputs(source_path, prototypes_path)` | Loads a valid source rover and four terrain prototypes, checks their identity and verifies that the proposed search ranges can remain within official bounds. |
| `make_candidate(source, prototypes, point)` | Converts normalized search coordinates into mask scales, blends and output adjustments. It exports a normal native chromosome while protecting unrelated network parameters and configuration choices. |
| `mutate_and_cross(population, parent_index, rng, mutation, crossover)` | Implements DE/rand/1/bin: select three donors, add a scaled difference, repair bounds and cross coordinates with a parent. At least one donor coordinate is used. |
| `initial_population(size, rng)` | Includes the exact source candidate and mixes nearby proposals with broader random proposals. This balances preserving useful behavior and exploring other settings. |
| `rank(result)` | Returns `(-collected, fitness)`, so ordinary tuple comparison prioritizes reliability before mean score. |
| `identity_for(...)` | Records settings, input/code/data hashes and runtime versions. Resume is rejected if those identities differ. |
| `check_setup(source, prototypes)` | Checks endpoint/random exports, unit-coordinate preservation and bounded DE operations without running native missions. |
| `compact_result(result, point, output)` | Stores the small amount of result data needed for selection while leaving full case evidence in its own folder. |
| `target_reached(result, target)` | Tests whether a candidate satisfies both the collection-count and fitness targets. |
| `selected_results(state)` | Finds the collection-first leader and a separately labelled pure-fitness leader. Keeping both makes their different objectives explicit. |
| `write_status(...)` | Saves readable progress, current leaders and selected candidate files after interruption or completion. |
| `evaluate_point(...)` | Builds a proposed rover and runs or resumes its all-scenario evaluation. An already measured identical chromosome can reuse its result. |
| `public_fitness(candidate, budget)` | Calls the challenge's public `udp.fitness()` with a deadline guard. The campaign uses this additional confirmation when the combined target is reached. |
| `run_campaign(...)` | Manages initial evaluation, generations, selection, exact resumption and independent leader confirmation. It saves a pending trial and random state before execution, so interruption does not silently generate a different trial. |
| `main(argv)` | Parses search settings, validates them, loads inputs and selects a local or explicit cloud budget. |

## `spatial.py`: proposals based on estimated travel time

**Objective:** create useful masks before native mission search. Its approximation suggests proposals; it does not replace challenge fitness.

| Function | Purpose |
|---|---|
| `_digest(path)` | Hashes cached route or source files to detect incompatible reuse. |
| `_save_arrays(path, **arrays)` | Writes compressed array checkpoints through a temporary file and atomic replacement. |
| `build_routes(budget, cachefolder, spacing)` | Samples complete start-to-target routes for all 30 cases and extracts official local terrain patches. It includes route tails beyond where unsuccessful 500-step journeys stopped. |
| `speed_matrix(forms, patches)` | Calculates the official mask/terrain speed relationship for many combinations at once using differentiable tensor operations. |
| `rollout(arc, factors, budget)` | Estimates travel along a fixed spatial route while respecting greedy form choice, cooldown and movement order. It returns travel-time estimates and how much distance each form covers in each spatial cell. |
| `fit_masks(source_forms, routes, budget, output, ...)` | Alternates route assignments with Adam updates to mask values. The loss estimates travel time and penalizes deadline overruns, protected-case damage and excessive mask drift. |
| `fit_masks.assign(speeds)` | Refreshes approximate form schedules using the current speed matrix. |
| `fit_masks.save_state(update)` | Saves masks, optimizer state, assignments and logs so compatible fitting can resume. |

## `report.py`: final result and evidence

| Function | Purpose |
|---|---|
| `read_scores(path)` | Reads the 30 unique map/scenario rows from a CSV report and puts them into a consistent order. |
| `evidence_from_folder(folder)` | Reassembles all case checkpoints into a score table and six-by-five collection of routes, checking each recorded journey. |
| `promote_verified(...)` | Publishes a selected chromosome, metadata, score tables, both route recordings and plots only after original and repeat evidence agree. For imported results, the supplied evaluation identity preserves the actual cloud runtime rather than relabelling it as a local simulation. |
| `import_protected(path)` | Imports an earlier protected baseline and its evidence after validating identity and runtime compatibility. |
| `verify_artifacts()` | Checks delivered file hashes, candidate validity, identical independent evidence and reconstructed scores without new missions. |
| `plot_artifacts(show=False)` | Produces trajectory and mask figures from saved final evidence. With `show=True`, keeps the figures open and calls `plt.show()` for interactive viewing. |

## `import_results.py`: verify downloaded results before selection

**Objective:** validate completed search results, identify the best confirmed candidate and preserve its original evaluation environment.

| Function | Purpose |
|---|---|
| `verify_archive(path)` | Validates archive paths, file hashes, package metadata and simulator/data identities. |
| `read_leader(archive, campaign)` | Validates one campaign leader's chromosome, bounds, native round trip and fingerprint. It requires 30 case records matching an independent repeat and reconstructs collection and scores from their routes. |
| `import_archive(...)` | Reads both campaign leaders, selects by collection count then fitness, and promotes the winner with its genuine evaluation-runtime identity. It exports a search summary, selected parameters and import proof while running zero missions. |
| `main()` | Provides the command-line interface for a result ZIP and the requested import operation. |

## Native `morphing_udp.py`: challenge simulation

**Objective:** implement the supplied terrain, rover dynamics, neural controller and official score. Final optimization changes chromosomes; it does not replace the simulator's movement or scoring rules.

| Function / method | Purpose |
|---|---|
| `conv_output_shape(...)` | Calculates convolution output dimensions from kernel, stride, padding and dilation. |
| `get_conv_size(network_setup)` | Finds the flattened size of the terrain-processing branch for dense-layer construction. |
| `get_number_of_parameters(network_setup)` | Counts weights and biases needed to slice the chromosome into network tensors. |
| `minimal_angle_diff(target_angle, moving_angle)` | Wraps the signed angular error into the shortest-turn interval around zero. |
| `velocity_function(form, mode_view)` | Compares a form with the local terrain using normalized shape and magnitude agreement, then returns a speed factor. |
| `distance_to_velocity(x)` | Converts the terrain mismatch into speed using `1 / (1 + x³)`. |
| `Record.__init__()` / `__getitem__()` | Creates and accesses the map/scenario trajectory store. |
| `Record.add(...)` | Appends recorded simulation variables to the appropriate mission. |
| `ax_for_plotting(...)` | Selects a subplot for the native plotting helpers. |
| `Controller.__init__(chromosome)` | Creates native layers and installs the chromosome's parameters and configuration choices. |
| `Controller.forward(landscape, state, past_inp)` | Runs one controller call and returns morph request, steering and new recurrent state. |
| `Controller.chromosome` | Serializes current controller parameters and configuration codes back into the required order. |
| `Controller._set_weights_from_chromosome(...)` | Slices and reshapes flat chromosome values into weight tensors. |
| `Controller._set_biases_from_chromosome(...)` | Installs bias tensors from their designated chromosome section. |
| `Controller._init_pooling_layer(...)` | Decodes a pooling code into max or average pooling. |
| `Controller._init_activation_function(...)` | Decodes an activation code into its corresponding nonlinear function. |
| `Controller._turn_off_gradients()` | Disables gradient tracking for ordinary simulator evaluation, where no backpropagation is performed. |
| `Rover.__init__(chromosome)` | Builds four form masks and a controller from the complete candidate. |
| `Rover.chromosome` | Exports the masks and controller together as one candidate vector. |
| `Rover.direction` | Converts heading into a two-dimensional direction vector using cosine and sine. |
| `Rover.onehot_representation_of_mode` | Encodes the active form with one 1 and three 0s. |
| `Rover.reset(start_position)` | Resets mission-dependent state, including memory, without changing the candidate's masks or weights. |
| `Rover.velocity_calculation(mode_view)` | Evaluates the active form's speed on current local terrain. |
| `Rover.get_best_mode(mode_view)` | Compares all four forms and returns the currently fastest one. |
| `Rover.update_rover_state(...)` | Builds controller inputs, handles morph cooldown and applies movement and steering in native order. |
| `MysteriousMars.__init__()` | Loads terrain maps and their dimensions. |
| `MysteriousMars.extract_local_view(...)` | Extracts the large controller view and rotated small form-matching patch around the rover. |
| `morphing_rover_UDP.__init__()` | Creates the challenge environment and parameter bookkeeping. |
| `get_bounds()` / `get_nix()` | Return the candidate's allowed bounds and number of integer configuration entries. |
| `fitness(chromosome, detailed_results)` | Evaluates all native scenarios and returns the aggregate challenge fitness. |
| `pretty(chromosome, verbose)` | Presents per-scenario results in a readable table. |
| `example()` | Loads the challenge's supplied example chromosome. |
| `run_single_scenario(...)` | Resets a rover, runs one mission until collection/failure/timeout and returns its score components. |
| `plot(...)` / `plot_modes(...)` | Run the native visualization workflow for journeys or show the four form masks. |
| `_plot_trajectory_of_single_scenario(...)` | Draws one mission's saved path and markers. |
| `_plot_modes_of_single_scenario(...)` | Plots the active form over simulation time. |
| `_plot_mode_efficiency_of_single_scenario(...)` | Plots recorded speed efficiency over time. |

The saved rover and its evidence are in `artifacts/`. Candidate generation, evaluation and reporting are separate operations, allowing the result to be inspected without rerunning optimization.
