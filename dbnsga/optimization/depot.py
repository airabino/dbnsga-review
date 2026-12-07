class Depot():

    def __init__(self, **kwargs):

        self.location = kwargs.get('location', '')

        # Depot capacity pricing tiers:
        #   {depot: [(threshold, price), ...], ...}
        # When a depot's vehicle count reaches a tier's threshold, that
        # tier's price is added to cost. Tiers stack - a depot with 100
        # vehicles pays for every tier whose threshold is <= 100.
        self.vehicle_capacity_cost = kwargs.get('vehicle_capacity_cost', [])
        self.vehicle_capacity_cost = sorted(self.vehicle_capacity_cost, key = lambda t: t[0])

        self.port_capacity_cost = kwargs.get('port_capacity_cost', [])
        self.port_capacity_cost = sorted(self.port_capacity_cost, key = lambda t: t[0])

        # Time-scaling costs (e.g. driver labor) for vehicles based at the depot
        self.time_scaling_cost = kwargs.get('time_scaling_cost', {})

        # Energy-scaling costs for vehicles based at the depot
        self.energy_scaling_cost = kwargs.get('energy_capacity', {})

        # Probability for generation and mutation
        self.probability = kwargs.get('probability', 1.0)

    def next_vehicle_cost(self, count, increment=1):

        base_cost = 0.
        incremental_cost = 0.

        for threshold, price in self.vehicle_capacity_cost:

            if count >= threshold:

                base_cost += price

            if count + increment >= threshold:

                incremental_cost += price

        return incremental_cost - base_cost

    def next_port_cost(self, count, increment=1):

        base_cost = 0.
        incremental_cost = 0.

        for threshold, price in self.port_capacity_cost:

            if count >= threshold:

                base_cost += price

            if count + increment >= threshold:

                incremental_cost += price

        return incremental_cost - base_cost