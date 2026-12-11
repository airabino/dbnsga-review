import numpy as np

from collections import defaultdict

from scipy.stats import norm

def _epa(npv, r, n):

    return npv / n if r == 0 else (npv * r) / (1 - (1 + r) ** (-n))

class Objective():
    '''
    An objective is used to evaluate a solution
    '''

    def __init__(self, **kwargs):

        self.minimize = kwargs.get('minimize', True)

    def evaluate_solution(self, network, solution):

        cost = 0.

        return cost

class Total_Cost(Objective):
    '''
    Equivalent Periodic Annuity (EPA) of Net Present Value (NPV) of total cost of
    ownership for a fleet

    NPV = sum([c_i / (1 + r)^(i) for i in n])
    EPA = (NPV * r) / (1 - (1 + r))^(-n))
    '''

    def __init__(self, **kwargs):

        self.schedules_per_period = kwargs.get('schedules_per_period', 1)
        self.discount_rate = kwargs.get('discount_rate', 0)

        self.operational = Operational_Cost(**kwargs)
        self.capital = Capital_Cost(**kwargs)

    def evaluate_solution(self, network, solution):

        cost = 0.

        cost += self.capital.evaluate_solution(network, solution)
        cost += self.operational.evaluate_solution(network, solution)

        return cost

    def describe(self, network, solution, cost = {}):

        cost['capital'] = self.capital.describe(network, solution)
        cost['operational'] = self.operational.describe(network, solution)

        return cost

class Operational_Cost(Objective):
    '''
    Operational costs scale with operational time - i.e. time not in depot.
    The amount of operational time per investment period is computed as follows:

    1. From the state occupation stationary distribution, the portion of total
    tiem that is operational time is computed
    2. Operational time portion is multiplied by the total_time_per_period
    attribute to produce total operational time
    3. Total operational time is multiplied by the operational_cost attribute
    of the vehicle
    '''

    def __init__(self, **kwargs):

        self.schedules_per_period = kwargs.get('schedules_per_period', 1)
        self.discount_rate = kwargs.get('discount_rate', 0)

    def evaluate_solution(self, network, solution):

        cost = 0.

        cost += self.vehicles(network, solution)
        cost += self.stations(network, solution)
        cost += self.drivers(network, solution)

        return cost

    def describe(self, network, solution, cost = {}):

        cost['vehicles'] = self.vehicles(network, solution)
        cost['stations'] = self.stations(network, solution)
        cost['drivers'] = self.drivers(network, solution)

        return cost
    
    def drivers(self, network, solution):

        '''
        Time costs - costs like driver pay which scale with time not
        spent in depots
        '''

        epa = 0.

        discount = 1 + self.discount_rate

        for tour in solution.tours:

            driver = tour['driver']

            period_cost = (
                self.schedules_per_period * tour['duration'] * driver.driving_cost
                )

            npv = sum(
                [period_cost / discount ** p for p \
                in list(range(driver.service_periods))]
            )

            epa += _epa(npv, self.discount_rate, driver.service_periods)

        return epa

    def stations(self, network, solution):
        '''
        Station operational  costs scale with energy dispensed
        '''

        epa = 0.

        discount = 1 + self.discount_rate

        for event in solution.supply_events:

            port = event['port']

            period_cost = (
                self.schedules_per_period * event['energy'] * port.operational_cost
                )

            npv = sum(
                [period_cost / discount ** p for p in list(range(port.service_periods))]
            )

            epa += _epa(npv, self.discount_rate, port.service_periods)

        return epa

    def vehicles(self, network, solution):

        '''
        Time costs - costs like driver pay which scale with time not
        spent in depots
        '''

        epa = 0.

        discount = 1 + self.discount_rate

        for tour in solution.tours:

            vehicle = tour['vehicle']

            period_cost = (
                self.schedules_per_period * tour['duration'] * vehicle.operational_cost
                )

            npv = sum(
                [period_cost / discount ** p for p \
                in list(range(vehicle.service_periods))]
            )

            epa += _epa(npv, self.discount_rate, vehicle.service_periods)

        return epa

class Capital_Cost(Objective):

    def __init__(self, **kwargs):

        self.discount_rate = kwargs.get('discount_rate', 0)

    def evaluate_solution(self, network, solution):

        cost = 0.

        cost += self.vehicles(network, solution)
        cost += self.stations(network, solution)
        cost += self.drivers(network, solution)

        return cost

    def describe(self, network, solution, cost = {}):

        cost['vehicles'] = self.vehicles(network, solution)
        cost['stations'] = self.stations(network, solution)
        cost['drivers'] = self.drivers(network, solution)

        return cost
    
    def drivers(self, network, solution):

        epa = 0.

        discount = 1 + self.discount_rate

        driver_type_counts = {d: 0 for d in network.driver_types.keys()}

        for depot, drivers in solution.fleet['drivers'].items():
            for driver in drivers:

                driver_type_counts[driver] += 1

        for driver_type, count in driver_type_counts.items():

            driver_type_obj = network.driver_types[driver_type]

            total_drivers = count
            employed_drivers = driver_type_obj.employed
            net_drivers = total_drivers - employed_drivers

            if net_drivers < 0:

                npv = driver_type_obj.layoff_cost * -net_drivers

            elif net_drivers > 0:

                npv = driver_type_obj.hiring_cost * net_drivers

            else:

                npv = 0

            epa += _epa(npv, self.discount_rate, driver_type_obj.service_periods)

        return epa

    def vehicles(self, network, solution):

        epa = 0.

        discount = 1 + self.discount_rate

        vehicle_type_counts = {d: 0 for d in network.vehicle_types.keys()}

        for depot, vehicles in solution.fleet['vehicles'].items():
            for vehicle in vehicles:

                vehicle_type_counts[vehicle] += 1

        for vehicle_type, count in vehicle_type_counts.items():

            vehicle_type_obj = network.vehicle_types[vehicle_type]

            total_vehicles = count
            owned_vehicles = vehicle_type_obj.owned
            net_vehicles = total_vehicles - owned_vehicles

            if net_vehicles < 0:
                # Vehicles need to be sold

                npv = vehicle_type_obj.divestment_cost * -net_vehicles

            elif net_vehicles > 0:
                # Vehicles need to be purchased

                # Periodical cash flows
                cash_flows = [vehicle_type_obj.unit_cost]

                for period in range(vehicle_type_obj.service_periods):

                    cash_flow = vehicle_type_obj.annual_cost

                    cash_flows.append(cash_flow / discount ** period)

                cost_per_vehicle = sum(cash_flows)

                npv = (
                    vehicle_type_obj.fixed_cost * (owned_vehicles == 0) +
                    cost_per_vehicle * net_vehicles
                    )

            else:

                npv = 0

            epa += _epa(npv, self.discount_rate, vehicle_type_obj.service_periods)

        return epa

    def stations(self, network, solution):

        epa = 0.

        discount = 1 + self.discount_rate

        supply_type_counts = {d: 0 for d in network.supply_types.keys()}

        for depot, ports in solution.fleet['ports'].items():
            for port in ports:

                supply_type_counts[port] += 1

        for supply_type, count in supply_type_counts.items():

            supply_type_obj = network.supply_types[supply_type]

            total_ports = count
            owned_ports = supply_type_obj.owned
            net_ports = total_ports - owned_ports

            if net_ports < 0:

                npv = supply_type_obj.divestment_cost * -net_ports

            elif net_ports > 0:

                # Periodical cash flows
                cash_flows = [supply_type_obj.unit_cost]

                for period in range(supply_type_obj.service_periods):

                    cash_flow = supply_type_obj.annual_cost

                    cash_flows.append(cash_flow / discount ** period)

                cost_per_port = sum(cash_flows)

                npv = (
                    supply_type_obj.fixed_cost * (owned_ports == 0) +
                    cost_per_port * net_ports
                    )

            else:

                npv = 0

            epa += _epa(npv, self.discount_rate, supply_type_obj.service_periods)


        return epa

class Minimize_Fleet_Portion(Objective):
    '''
    Calculates the portion of vehicles defined in 'included' argument and returns as cost.
    '''
    def __init__(self, fleet='vehicles', **kwargs):

        self.fleet = fleet # vehicles, ports, drivers
        self.included = kwargs.get('included', [])
    
    def evaluate_solution(self, network, solution):

        cost = 0.

        n_included = 0
        n_total = 0

        for depot, vehicles in solution.fleet[self.fleet].items():

            for vehicle in vehicles:

                n_total += 1

                if vehicle in self.included:

                    n_included += 1

        cost = n_included / n_total

        return cost

class Minimize_Trip_Portion(Objective):
    '''
    An objective is used to evaluate a solution
    '''

    def __init__(self, **kwargs):

        self.included = kwargs.get('included', [])

    def evaluate_solution(self, network, solution):

        included_trips = 0
        total_trips = 0

        for tour in solution.tours:

            total_trips += len(tour['trips'])

            if tour['vehicle_type'] in self.included:

                included_trips += len(tour['trips'])

        return included_trips / total_trips