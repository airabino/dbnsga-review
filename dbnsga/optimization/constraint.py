import numpy as np

class Constraint():
    '''
    An objective is used to evaluate a solution
    '''

    def __init__(self, penalty=1, **kwargs):

        self.penalty = penalty

    def evaluate(self, network, solution):

        return 0

# class Roster_Portion(Constraint):

#     def __init__(self, included=[], portion=0, penalty=1, **kwargs):

#         self.included = included
#         self.portion = portion
#         self.penalty = penalty

#     def evaluate(self, network, solution):

#         n_included = 0
#         n_total = 0

#         for depot, drivers in solution.roster.items():

#             for driver in drivers:

#                 n_total += 1

#                 if driver in self.included:

#                     n_included += 1

#         compliant = n_included / n_total >= self.portion

#         return self.penalty * (not compliant)

class Fleet_Portion(Constraint):

    def __init__(self, fleet='vehicles', included=[], portion=0, penalty=1, **kwargs):

        self.fleet = fleet # vehicles, ports, drivers
        self.included = included
        self.portion = portion
        self.penalty = penalty

    def evaluate(self, network, solution):

        n_included = 0
        n_total = 0

        for depot, vehicles in solution.fleet[self.fleet].items():

            for vehicle in vehicles:

                n_total += 1

                if vehicle in self.included:

                    n_included += 1

        compliant = n_included / n_total >= self.portion

        return self.penalty * (not compliant)

class Depot_Capacity(Constraint):

    def __init__(self, penalty=1, **kwargs):

        self.penalty = penalty

    def evaluate(self, network, solution):

        penalty = 0

        for depot, vehicles in solution.fleet['vehicles'].items():

            size = sum([network.vehicle_types[v].size for v in vehicles])

            if size > network.depots[depot].vehicle_capacity:

                penalty += self.penalty

        for depot, ports in solution.fleet['ports'].items():

            size = sum([network.supply_types[p].size for p in ports])

            if size > network.depots[depot].port_capacity:

                penalty += self.penalty

        return penalty