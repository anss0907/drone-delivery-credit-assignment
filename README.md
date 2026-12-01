# Credit Assignment in Cooperative Drone Delivery

This project compares Shared Reward (Central-V), Dr.Reinforce, and COMA for three delivery drones in a 6 × 6 grid city.

## Papers

1. **Foerster et al. (2018).** [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926). AAAI. Introduces COMA, which uses a centralized critic to estimate each agent's contribution by varying its action while holding the others fixed. The paper also evaluates Central-V, the project's shared-reward baseline.
2. **Castellini et al. (2021).** [Difference Rewards Policy Gradients](https://arxiv.org/abs/2012.11258v1). AAMAS. Introduces Dr.Reinforce, which compares the observed team reward with the rewards that would result from alternative actions by one agent.
3. **Ng, Harada, and Russell (1999).** [Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf). ICML. Introduces the potential-based reward shaping used in the distance-shaping experiment.
