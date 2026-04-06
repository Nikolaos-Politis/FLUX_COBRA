import cobra
from cobra.io import load_model
from cobra.sampling import sample
import numpy as np
import matplotlib.pyplot as plt


model = cobra.io.load_model("iJO1366")
for rxn in model.reactions:
    if "biomass" in rxn.id.lower():
        print(rxn.id)

model.reactions.EX_glc__D_e.bounds = (-10, 0)   # glucose uptake
model.reactions.EX_o2_e.bounds = (-20, 0)      # oxygen

biomass = model.reactions.get_by_id("BIOMASS_Ec_iJO1366_WT_53p95M")
pyk = model.reactions.get_by_id("PYK")

model.objective = biomass
max_growth = model.optimize().objective_value

growth_values = np.linspace(0.05, max_growth, 15)
pyruvate_opt = []

for g in growth_values:
    with model:
        biomass.bounds = (g, g)      # fix growth
        model.objective = pyk        # maximize pyruvate
        
        sol = model.optimize()
        
        if sol.status == "optimal":
            pyruvate_opt.append(sol.objective_value)
        else:
            pyruvate_opt.append(np.nan)


model.objective = biomass

samples = sample(model, n=10000, method="achr")

growth_sample = samples["BIOMASS_Ec_iJO1366_WT_53p95M"]
pyruvate_sample = samples["PYK"]

plt.figure(figsize=(8,6))

plt.scatter(growth_sample, pyruvate_sample, alpha=0.3, label="Feasible space")

plt.plot(growth_values, pyruvate_opt, marker='o', label="Pareto front")

plt.xlabel("Growth (Biomass)")
plt.ylabel("Pyruvate production (PYK flux)")
plt.title("Growth vs Pyruvate Trade-off")
plt.legend()
plt.grid()

plt.show()