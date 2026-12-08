import os
import sys
import time
import numpy as np
import networkx as nx

class Port_Type():

	def __init__(self, **kwargs):

		self.type = kwargs.get('type', 'port')

		# Supply type
		self.energy_type = kwargs.get('energy_type', '')

		# Maximum rate of energy resupply
		self.resupply_rate = kwargs.get('resupply_rate', 1)

		# Excess time
		self.operating_time = kwargs.get('operating_time', 0)

		# Efficiency of resupply equipment
		self.efficiency = kwargs.get('efficiency', 1)

		# Portion ot time that the bust is available
		self.availability = kwargs.get('availability', 1)

		# Number of type in existing fleet
		self.owned = kwargs.get('owned', 0)

		# Cost parameters
		self.fixed_cost = kwargs.get('fixed_cost', 0) # Cost to purchase at least one
		self.unit_cost = kwargs.get('unit_cost', 0) # Cost per vehicle
		self.annual_cost = kwargs.get('annual_cost', 0) # Recurring period costs
		self.service_periods = kwargs.get('service_periods', 1) # Vehicle length of service
		self.divestment_cost = kwargs.get('divestment_cost', 0)

		# Energy-scaling costs for vehicles based at the depot
		self.operational_cost = kwargs.get('operational_cost', 0.)

		# Size of the vehicle relative for lot capacity
		self.size = kwargs.get('size', 1)

		# Probability for generation and mutation
		self.probability = kwargs.get('probability', 1.0)

	def resupply_time(self, vehicle, energy):

		power = min([vehicle.resupply_rate, self.resupply_rate])

		event_time = energy / power + self.operating_time

		return event_time