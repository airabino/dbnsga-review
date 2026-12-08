import numpy as np

class Depot():

    def __init__(self, **kwargs):

        self.location = kwargs.get('location', '')

        self.vehicle_capacity = kwargs.get('vehicle_capacity', np.inf)
        self.port_capacity = kwargs.get('port_capacity', np.inf)

        # Probability for generation and mutation
        self.probability = kwargs.get('probability', 1.0)