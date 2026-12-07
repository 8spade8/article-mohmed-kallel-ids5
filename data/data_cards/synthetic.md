# Simulated smart-port telemetry

**Provenance.** Generated locally by `src/simulation.py`. The experiment record pins a source/configuration hash, dataset hash, software versions and seed. STANDARD uses seeds 42, 71 and 199.

**Hydraulic.** Four observed pressures, PM2, PM7, PM25 and PM33, are sampled at 10 Hz. The simulator tracks a charge/discharge process and assigns demand to four available state codes. It inserts leakage, weak pumping or intermittent demand in selected validation/test episodes. The simulation records latent state and event dates. Observation-based state and completed pressure-cycle intervals are the classifier inputs. Each reference is fitted only on training; scored windows advance every two minutes with eight minutes of history.

**Inverter.** Six inverter and six motor temperatures, two hoist torque references, two speed references, three error-status slots, ambient temperature and engine temperature are sampled once per minute. The generator simulates loads, ambient variation, asset-specific coefficients, cooling degradation and independent noise. Fault onset, precursor onset, asset ID, episode ID, timestamps and fault severity are available for partitioning, auditing or labels.

**Splits.** T1 simulates six incident cohorts. Three train, one validates and two test. T2 has 15 machines with eight episodes each per standard seed. Train machines 0–7, validation machines 8–9, and test machines 10–14 occupy increasing time bands. Stress tests change only held-out observations. The diagnostic row and metadata controls address the effects of dependence and shortcuts.

**Intended use.** Educational audit, reproducible ablations and sensitivity tests. Simulated onset labels and thermal coefficients are engineering assumptions. Scenario realism and actual port performance require independently collected field telemetry.
