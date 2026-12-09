import numpy as np

class Driver_Type():

	def __init__(self, **kwargs):

		self.type = kwargs.get('type', 'driver')

		self.driving_time = kwargs.get('driving_time', np.inf)
		self.total_time = kwargs.get('total_time', np.inf)

		if self.total_time < self.driving_time:
			### raise an exception here ###

			self.total_time = self.driving_time

		# Portion of time that the driver is available
		self.availability = kwargs.get('availability', 1)

		# Number of type currently employed
		self.employed = kwargs.get('employed', 0)

		# Cost parameters
		self.hiring_cost = kwargs.get('hiring_cost', 0.) # Fixed cost per driver
		self.layoff_cost = kwargs.get('layoff_cost', 0.)
		self.driving_cost = kwargs.get('driving_cost', 0.) # Driving time-scaling cost
		self.overhead_rate = kwargs.get('overhead_rate', 0.)

		self.service_periods = kwargs.get('service_periods', 1) # Vehicle length of service

		# Probability for generation and mutation
		self.probability = kwargs.get('probability', 1.0)