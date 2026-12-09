class Vehicle_Type():

	def __init__(self, **kwargs):

		self.type = kwargs.get('type', 'vehicle')

		# Supply type - vehicles may have multiple
		self.supply_types = kwargs.get('supply_types', [])
		
		# Driver types capable of driving this vehicle type
		self.driver_types = kwargs.get('driver_types', [])

		# Maximum amount of energy storage
		self.energy_capacity = kwargs.get('energy_capacity', 1)

		# Maximum rate of energy resupply
		self.resupply_rate = kwargs.get('resupply_rate', 1)

		# Energy consumption rate
		self.consumption = kwargs.get('consumption', 1)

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

		# Time-scaling costs (e.g. driver labor) for vehicles based at the depot
		self.operational_cost = kwargs.get('operational_cost', 0.)

		# Size of the vehicle relative for lot capacity
		self.size = kwargs.get('size', 1)

		# Probability for generation and mutation
		self.probability = kwargs.get('probability', 1.0)

	def energy(self, tour, **kwargs):

		energy_consumed = self.consumption * tour['distance']

		return energy_consumed