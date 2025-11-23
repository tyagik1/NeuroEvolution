import numpy as np
import matplotlib.pyplot as plt
import perceptron as pp

class EvolutionaryAlgorithm():
    def __init__(self, ff, gs, b, mp, rp, g, p):
        self.ff = ff # Fitness Function
        self.gs = gs # Gene Size
        self.b = b # List of barrier values for each gene
        self.mp = mp # Mutation Probability determines mutation size
        self.rp = rp # Recombination Probability
        self.g = g # Generations
        self.p = p # Population

        # Initialize population with random genes within barriers
        self.i = np.zeros((self.p, self.gs))
        for i in range(self.p):
            for j in range(self.gs):
                # Random value between barrier min and max
                self.i[i][j] = np.random.rand() * (self.b[j][1] - self.b[j][0]) 
        self.fHistory = np.zeros(self.g) # Fitness History
        self.t = self.g*self.p # Total number of tournaments per generation
        self.gene = self.i[0] # Best gene placeholder

    def run(self):
        # Loop over generations
        for i in range(self.g):
            bestF = 0.0 # Track best fitness in this generation
            # Run tournaments for this generation
            for j in range(self.t):
                print(f"Running Gen {i + 1}/{self.g} Tournament {j + 1}/{self.t}")

                # Randomly select two individuals
                a = np.random.randint(0, self.p)
                b = np.random.randint(0, self.p)
                while a == b:
                    b = np.random.randint(0, self.p)

                # Evaluate fitness
                fA = self.ff(self.i[a])
                fB = self.ff(self.i[b])

                # Determine winner and loser
                winner = a
                loser = b
                if fA < fB:
                    winner = b
                    loser = a

                # Update best gene if necessary
                if self.ff(self.i[winner]) >= bestF:
                    bestF = self.ff(self.i[winner])
                    self.gene = self.i[winner]

                # Recombination: copy genes from winner to loser
                for k in range(self.gs):
                    if np.random.random() < self.rp:
                        self.i[loser][k] = self.i[winner][k]

                # Mutation: add Gaussian noise to loser's genes
                for k in range(self.gs):
                    self.i[loser][k] += np.random.normal(
                        self.mp*(-1*(self.b[k][1] - self.b[k][0]))/5,
                        self.mp*(self.b[k][1] - self.b[k][0]), size = 1
                    )
                    # Clip to remain within barrier
                    self.i[loser][k] = np.clip(self.i[loser][k], self.b[k][0], self.b[k][1])

            # Record best fitness of generation
            self.fHistory[i] = bestF

        print(f"Fitness Acheived: {self.fHistory[-1]}")

        # Plot fitness progression over generations
        plt.plot(self.fHistory)
        plt.xlabel("Generations")
        plt.ylabel("Fitness")
        plt.title(f"Evolution with Population = {self.p}, Mutation Probability = {self.mp}, Recombination Probability = {self.rp}")
        plt.show()

        # Save best gene for later use
        np.save(f"gene.npy", self.gene)

class BraitenbergVehicle():
    def __init__(self, gene):
        self.x = 0.0 # X-position
        self.y = 0.0 # Y-position
        self.o = np.random.choice([0, 0.5, 1, 1.5])*np.pi # Orientation
        self.v = 1.0 # Velocity
        self.r = 1.0 # Size

        # Sensor readings
        self.ls = 0.0 # Left Sensor
        self.rs = 0.0 # Right Sensor

        # Motor outputs
        self.lm = 0.0 # Left Motor
        self.rm = 0.0 # Right Motor

        # Sensor configuration
        self.a = gene[-2] # Angle offset of sensors
        self.rsX = self.r*np.cos(self.o+self.a) # X-position of right sensor
        self.rsY = self.r*np.sin(self.o+self.a) # Y-position of right sensor
        self.lsX = self.r*np.cos(self.o-self.a) # X-position of left sensor
        self.lsY = self.r*np.sin(self.o-self.a) # Y-position of left sensor

        # Control gains
        self.tg = 1/50 # Turning gain
        self.vg = 1/10 # Velocity gain
        self.sg = gene[-1] # Sensor gain

        # Neural network brain
        def sigmoid(x):
            x = np.clip(x, -300, 300)
            return 1/(1+np.exp(-x))

        self.brain = pp.NeuralNet(3, [5], 4, sigmoid) # 3 inputs, 5 hidden neurons, 4 outputs
        self.brain.setParams(gene)

    def move(self):
        # Forward pass through brain with sensor inputs
        self.brain.forward([self.ls, self.rs, self.sg])

        # Map NN outputs to control
        self.tg = self.brain.output[0]
        self.vg = self.brain.output[1]
        self.lm = self.brain.output[2]
        self.rm = self.brain.output[3]

        # Update orientation and velocity
        self.o += self.tg * (self.rm - self.lm)
        self.v = self.vg * (self.lm + self.rm)

        # Update position
        self.x += self.v*np.cos(self.o)
        self.y += self.v*np.sin(self.o)

        # Update sensor positions based on new orientation
        self.rsX = self.x + self.r*np.cos(self.o+self.a)
        self.rsY = self.y + self.r*np.sin(self.o+self.a)
        self.lsX = self.x + self.r*np.cos(self.o-self.a)
        self.lsY = self.y + self.r*np.sin(self.o-self.a)

    def sense(self, light, size):
        # Compute distance to light for each sensor
        self.ls = self.sg*np.sqrt((self.lsX - light.x)**2 + (self.lsY - light.y)**2)
        self.rs = self.sg*np.sqrt((self.rsX - light.x)**2 + (self.rsY - light.y)**2)

        # Clamp sensor readings
        self.ls = np.clip(self.ls, 0.0001, size)
        self.rs = np.clip(self.rs, 0.0001, size)

class LightSource():
    def __init__(self, size):
        # Random light position within bounds
        self.x = np.random.randint(1-size, size)
        self.y = np.random.randint(1-size, size)
        while (np.sqrt(self.x**2 + self.y**2) <= 1):
            self.x = np.random.randint(1-size, size)
            self.y = np.random.randint(1-size, size)

class History():
    def __init__(self, xHistory, yHistory):
        # Record of positions over time
        self.xHistory = xHistory
        self.yHistory = yHistory

class CartPole():
    def __init__(self, gene):
        # Physical parameters
        self.gravity = 9.86
        self.masscart = gene[-1]
        self.masspole = gene[-2]
        self.length = gene[-3] # Half pole length
        self.total_mass = self.masspole + self.masscart
        self.polemass_length = self.masspole * self.length

        # State variables
        self.x = 0.0
        self.x_dot = 0.0
        self.theta = 0.0
        self.theta_dot = 0.0

        self.force_mag = gene[-4] # Max force
        self.theta_threshold_radians = 1 * 2 * np.pi / 360 # Pole angle limit
        self.x_threshold = 2.4 # Cart position limit

        # Neural network brain
        def sigmoid(x):
            x = np.clip(x, -300, 300)
            return 1/(1+np.exp(-x))

        self.brain = pp.NeuralNet(9, [10], 2, sigmoid) # 9 inputs, 10 hidden, 2 outputs
        self.brain.setParams(gene)
        self.done = False

    def step(self):
        # Forward pass through NN
        self.brain.forward([self.masscart, self.masspole, self.length, self.x, self.x_dot, self.theta, self.theta_dot, self.force_mag, self.x_threshold])

        # Interpret outputs
        stepsize = np.clip(self.brain.output[0], 0.001, 0.1)
        action = np.clip(self.brain.output[1], -1, 1)

        # Compute force applied to cart
        force = action * self.force_mag
        costheta = np.cos(self.theta)
        sintheta = np.sin(self.theta)

        # Physics equations
        temp = (force + self.polemass_length * self.theta_dot * self.theta_dot * sintheta) / self.total_mass
        den = self.length * (4.0 / 3.0 - self.masspole * costheta * costheta / self.total_mass)
        thetaacc = (self.gravity * sintheta - costheta * temp) / den
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        # Update state
        self.x += stepsize * self.x_dot
        self.x_dot += stepsize * xacc
        self.theta += stepsize * self.theta_dot
        self.theta_dot += stepsize * thetaacc

        # Check termination conditions
        self.done = bool(self.x < -self.x_threshold or self.x > self.x_threshold or self.theta < -self.theta_threshold_radians or self.theta > self.theta_threshold_radians)
        if not self.done:
            return 1.0
        else:
            return 0.0

    def state(self):
        # Return current state vector
        return np.array([self.x, self.x_dot, self.theta, self.theta_dot])
