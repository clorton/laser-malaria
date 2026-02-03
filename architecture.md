# LaserFrames

- people : human agents
- nodes : geographic locations
- mozzie_larvae : eggs to larvae mosquito lifecycle
- mozzie_adults : adult mosquito lifecycle, male and female

# Components

- time : track any time based information as necessary, initially this component will only perform any pre-time step processing
- demographics : vital dynamics, births and non-disease deaths, for human agents
- interventions : set of available interventions components, on step, call each available intervention to invoke its effect
    - insecticide_treated_nets (ITN)
    - diagnostics (microscopy, rapid diagnostics, hrp2 detection)
    - insecticide_residual_spraying (IRS)
    - larvicides
    - reactive_case_detection (RCD)
    - seasonal_malaria_chemoprevention (SMC)
    - mass_drug_administration (MDA)
- vector_control_probabilities : allocate node level propoerties for probabilities used to steer mosquito dynamics
- vector_to_human : implement mosquito to human transmission logic
- human_intrahost : implement human intrahost model for disease progression
- symptoms : implement update of testable indicators for infected humans, e.g., fever
- human_to_vector : implement human to mosquito transmission logic
- vectors : implement vector lifecycle including progression of eggs to larvae to adult mosquitoes, adult mosquito mating behavior, and female mosquito feeding and egg laying
- human_migration : implement human migration between geographic nodes
- vector_migration : implement mosquito migration between geographic nodes
- results : contain set of analyzers each with a `step()` function to be invoked at the end of each timestep, generally, during simulation, analyzers will only collect necessary information and analyzers will have a `summarize()` or `reduce()` function to be invoked at the end of the simulation to calculate and provide overall analysis data

