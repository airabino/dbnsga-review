import numpy as np

from collections import defaultdict

from scipy.stats import norm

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
        # cost['depot_capacity'] = self.depot_capacity(network, solution)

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

        return cost

    def describe(self, network, solution, cost = {}):

        cost['vehicles'] = self.vehicles(network, solution)
        cost['stations'] = self.stations(network, solution)

        return cost

    def stations(self, network, solution):
        '''
        Station operational  costs scale with energy dispensed
        '''

        cost = 0.

        discount = 1 + self.discount_rate

        for event in solution.supply_events:

            port = event['port']

            period_cost = (
                self.schedules_per_period * event['energy'] * port.operational_cost
                )

            cost += sum(
                [period_cost / discount ** p for p in list(range(port.service_periods))]
            )

        return cost

    def vehicles(self, network, solution):

        '''
        Time costs - costs like driver pay which scale with time not
        spent in depots
        '''

        cost = 0.

        discount = 1 + self.discount_rate

        for tour in solution.tours:

            vehicle = tour['vehicle']

            period_cost = (
                self.schedules_per_period * tour['duration'] * vehicle.operational_cost
                )

            cost += sum(
                [period_cost / discount ** p for p \
                in list(range(vehicle.service_periods))]
            )

        return cost

class Capital_Cost(Objective):

    def __init__(self, **kwargs):

        self.discount_rate = kwargs.get('discount_rate', 0)

    def evaluate_solution(self, network, solution):

        cost = 0.

        cost += self.vehicles(network, solution)
        cost += self.stations(network, solution)

        return cost

    def describe(self, network, solution, cost = {}):

        cost['vehicles'] = self.vehicles(network, solution)
        cost['stations'] = self.stations(network, solution)

        return cost

    def vehicles(self, network, solution):

        cost = 0.

        discount = 1 + self.discount_rate

        vehicle_type_counts = defaultdict(int)

        for depot, vehicles in solution.fleet['vehicles'].items():
            for vehicle in vehicles:

                vehicle_type_counts[vehicle] += 1

        for vehicle_type, count in vehicle_type_counts.items():

            vehicle_type_obj = network.vehicle_types[vehicle_type]

            total_vehicles = count
            owned_vehicles = vehicle_type_obj.owned
            net_vehicles = total_vehicles - owned_vehicles

            if net_vehicles < 0:
                # Vehicles need to be purchased

                cost += vehicle_type_obj.divestment_cost * net_vehicles

            elif net_vehicles > 0:
                # Vehicles need to be divested

                # Periodical cash flows
                cash_flows = [vehicle_type_obj.unit_cost]

                for period in range(1, vehicle_type_obj.service_periods):

                    cash_flow = vehicle_type_obj.annual_cost

                    cash_flows.append(cash_flow / discount ** period)

                cost_per_vehicle = sum(cash_flows)

                cost += (
                    vehicle_type_obj.fixed_cost * (owned_vehicles == 0) +
                    cost_per_vehicle * net_vehicles
                    )

        return cost

    def stations(self, network, solution):

        cost = 0.

        discount = 1 + self.discount_rate

        supply_type_counts = defaultdict(int)

        for depot, ports in solution.fleet['ports'].items():
            for port in ports:

                supply_type_counts[port] += 1

        for supply_type, count in supply_type_counts.items():

            supply_type_obj = network.supply_types[supply_type]

            total_ports = count
            owned_ports = supply_type_obj.owned
            net_ports = total_ports - owned_ports

            if net_ports < 0:

                cost += supply_type_obj.divestment_cost * net_ports

            elif net_ports > 0:

                # Periodical cash flows
                cash_flows = [supply_type_obj.unit_cost]

                for period in range(1, supply_type_obj.service_periods):

                    cash_flow = supply_type_obj.annual_cost

                    cash_flows.append(cash_flow / discount ** period)

                cost_per_port = sum(cash_flows)

                cost += (
                    supply_type_obj.fixed_cost * (owned_ports == 0) +
                    cost_per_port * net_ports
                    )

        return cost

class Daily_Cost_Detailed(Objective):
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

    def __init__(self, tariff, **kwargs):

        self.tariff = tariff

    def energy_cost(self, tariff, events):

        period_finishes = np.array([c['finish'] for c in tariff['energy']])
        rates = np.array([c['rate'] for c in tariff['energy']])

        intervals = np.arange(
            0, max([e['finish'] for e in events]) + tariff['interval'],
            tariff['interval']
        )

        interval_indices = np.digitize(intervals, period_finishes)

        interval_rates = rates[interval_indices]
        # print(interval_rates * 3.6e6)

        starts = intervals[:-1]
        finishes = intervals[1:]

        energy = np.array([0. for _ in range(len(intervals))])
        power = np.array([0. for _ in range(len(intervals))])

        # Energy and power for each rate period
        for event in events:

            start_idx = np.digitize(event['start'], starts)
            finish_idx = np.digitize(event['finish'], finishes)

            # print(start_idx)

            intervening = list(range(start_idx + 1, finish_idx))

            time = np.array([0 for _ in range(len(intervals))])

            if start_idx == finish_idx:

                time[start_idx] = event['finish'] - event['start']

            else:
            
                time[start_idx] = intervals[start_idx] - event['start']
                time[finish_idx] = event['finish'] - intervals[finish_idx]

            for idx in intervening:

                time[idx] = finishes[idx] - starts[idx]

            energy += time / time.sum() * event['energy']
            power += (
                (time > 0 ) * event['energy'] / (event['finish'] - event['start'])
            )

        energy_cost = np.sum(energy * interval_rates)
        power_cost = 0.

        max_power = power.max()

        for bracket in tariff['power']:

            if max_power >= bracket['min']:

                if max_power > bracket['max']:

                    power_cost += bracket['rate'] * (bracket['max'] - bracket['min'])

                else:

                    power_cost += bracket['rate'] * (max_power - bracket['min'])

        return energy_cost + power_cost / tariff['billing_cycle']

    def evaluate_solution(self, network, solution):

        cost = 0.

        cost += self.vehicles(network, solution)
        cost += self.stations(network, solution)

        # print(cost)

        return cost

    def describe(self, network, solution, cost = {}):

        cost['vehicles'] = self.vehicles(network, solution)
        cost['stations'] = self.stations(network, solution)

        return cost

    def stations(self, network, solution):
        '''
        Station operational  costs scale with energy dispensed
        '''

        cost = 0.

        depot_supply_type = defaultdict(list)

        for event in solution.supply_events:

            energy_type = network.port_types[event['supply_type']].energy_type

            depot_supply_type[(event['depot'], energy_type)].append(event)

        for k, events in depot_supply_type.items():

            cost += self.energy_cost(self.tariff[k[1]], events)

        return cost

    def vehicles(self, network, solution):

        '''
        Time costs - costs like driver pay which scale with time not
        spent in depots
        '''

        cost = 0.

        for tour in solution.tours:

            vehicle = tour['vehicle']

            cost += tour['duration'] * vehicle.operational_cost

        return cost

class Minimize_Fleet_Portion(Objective):
    '''
    Calculates the portion of vehicles defined in 'included' argument and returns as cost.
    '''
    def __init__(self, **kwargs):

        self.included = kwargs.get('included', [])
    
    def evaluate_solution(self, network, solution):

        cost = 0.

        n_included = 0
        n_total = 0

        for depot, vehicles in solution.fleet['vehicles'].items():

            for vehicle in vehicles:

                n_total += 1

                if vehicle in self.included:

                    n_included += 1

        cost = n_included / n_total

        return cost