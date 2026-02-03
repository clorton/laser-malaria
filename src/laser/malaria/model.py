"""
Implement the main malaria model integrating humans, vectors, and interventions

This model class will have more LaserFrames than a basic S[E]I[R][S] model:

- people: LaserFrame for human hosts
- nodes: LaserFrame for geographic locations
- mosquitoes-adult: LaserFrame for mosquito vectors
- mosquitoes-larvae: LaserFrame for mosquito larvae
"""

import laser.generic as lg


class Model(lg.Model):
    """
    Extend laser.generic.Model with malaria-specific components: mosquito LaserFrames
    """
