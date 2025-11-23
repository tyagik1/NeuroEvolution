import perceptron as pp
import numpy as np
import matplotlib.pyplot as plt
import eas

def step(x):
    return x>0   # Step activation function (unused in this file)

def sigmoid(x):
    return 1/(1+np.exp(-x))   # Sigmoid activation

def fitnessFunction(gene):
    sum = 0
    duration = 100                # Number of simulation timesteps
    numLights = 10                # Number of random lights to test against
    lights = []                   # Store multiple light environments

    # Create random lights
    for i in range(numLights):
        light = eas.LightSource(int(np.sqrt(duration)))
        lights.append(light)

    # Create Braitenberg Vehicle using evolved gene
    vehicle = eas.BraitenbergVehicle(gene)

    # Test vehicle performance against each light
    for i in range(numLights):
        history = simVehicle(vehicle, duration, lights[i])

        # Initial distance vs final distance
        distance = np.sqrt((history.xHistory[0] - lights[i].x)**2 + (history.yHistory[0] - lights[i].y)**2)
        reached = np.sqrt((history.xHistory[-1] - lights[i].x)**2 + (history.yHistory[-1] - lights[i].y)**2)

        # Fitness contribution
        sum += np.clip(1 - (reached/distance), 0, 1)

    return sum/numLights          # Average fitness score


def simVehicle(vehicle, duration, light):
    # Track the (x,y) position of the vehicle over time
    xHistory = np.zeros(duration + 1)
    yHistory = np.zeros(duration + 1)

    xHistory[0] = vehicle.x
    yHistory[0] = vehicle.y

    # Simulate the vehicle moving toward (or away from) a light source
    for i in range(duration):
        vehicle.sense(light, int(np.sqrt(duration)))  # Sense environment
        vehicle.move()                                # Update position
        xHistory[i+1] = vehicle.x
        yHistory[i+1] = vehicle.y
    
    history = eas.History(xHistory, yHistory)         # Wrap into History object
    return history


def train(duration, dataset, target):
    # Create a small neural network: 2 inputs, 2 hidden neurons, 2 outputs
    neuron = pp.NeuralNet(2, [2], 2, sigmoid)
    
    error = np.zeros(duration)                        # Track training loss

    # Train over all trials
    for i in range(duration):
        error[i] = 0.0
        for j in range(len(dataset)):                 # Loop through all samples
            error[i] += neuron.train(dataset[j], target[j])

    # Plot error curve
    plt.plot(error)

    plt.xlabel("Training Trial")
    plt.ylabel("Error")
    
    plt.show()

    # Show decision boundary of the NN
    neuron.visualize(dataset, target, 100)
    return error


def visualize(error):
    # Plot multiple training runs
    plt.plot(error.T)

    plt.xlabel("Training Trial")
    plt.ylabel("Error")

    plt.show()


def getFitnessScore(history, lightXY):
    # Compute fitness based on distance change
    distance = np.sqrt((history.xHistory[0] - lightXY[0])**2 + (history.yHistory[0] - lightXY[1])**2)
    reached = np.sqrt((history.xHistory[-1] - lightXY[0])**2 + (history.yHistory[-1] - lightXY[1])**2)
    score = np.clip(1 - (reached/distance), 0, 1)

    return score


def showBVTogether(gene, numLights, duration):
    fitnessValues = np.zeros(numLights)

    # Test behavior on many random lights
    for i in range(numLights):

        light = eas.LightSource(int(np.sqrt(duration)))
        vehicle = eas.BraitenbergVehicle(gene)

        history = simVehicle(vehicle, duration, light)

        lightXY = np.zeros(2)
        lightXY[0] = light.x
        lightXY[1] = light.y

        fitnessValues[i] = getFitnessScore(history, lightXY)

        x = history.xHistory
        y = history.yHistory
        lightX = light.x
        lightY = light.y

        # Plot light source
        plt.plot(lightX, lightY, 'mo')

        # Plot full vehicle path
        plt.plot(x, y)

        # Plot start (red) and end (black)
        plt.plot(x[0], y[0], 'ro')
        plt.plot(x[-1], y[-1], 'ko')

        # Console output for analysis
        print(
            f"Vehicle {i+1}:=\n"
            f"Start: ({x[0]}, {y[0]})\n"
            f"End: ({x[-1]}, {y[-1]})\n"
            f"Light: ({lightX}, {lightY})\n"
            f"Score: {fitnessValues[i]}\n"
        )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Braitenberg Vehicle Movement Overview (All Vehicles)")
    plt.show()

    print(f"Fitness Value = {np.mean(fitnessValues)}")


def testBV():
    gene = np.load(f"gene.npy")     # Load evolved parameters
    duration = 100
    numLights = 20
    showBVTogether(gene, numLights, duration)


def classicProblem(gene):
    sum = 0
    duration = 100000               # Steps per evaluation
    repetitions = 1                 # Number of rollouts

    # Evaluate CartPole using evolved gene parameters
    for i in range(repetitions):
        cart = eas.CartPole(gene)
        for j in range(duration):
            sum += cart.step()      # Step returns reward/score

    return sum/(duration*repetitions)


def testProblem():
    gene = np.load(f"gene.npy")     # Load evolved policy

    sum = 0
    duration = 100
    repetitions = 20
    cart = eas.CartPole(gene)

    # Multiple rollouts for evaluation
    for i in range(repetitions):
        for j in range(duration):
            sum += cart.step()

    print(f"Fitness: {sum/(duration*repetitions)}")


def runNN():
    duration = 10000 # Number of trials

    # XOR-like dataset
    dataset = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    target = [[0, 0], [1, 1], [1, 1], [0, 0]]

    repetitions = 10

    error = np.zeros((repetitions, duration))

    # Train several times for comparison
    for i in range(repetitions):
        error[i] = train(duration, dataset, target)

    visualize(error)


def runBV():
    # Network structure used inside Braitenberg-based neuroevolution
    inputs = 3
    hidden = [5]
    outputs = 4

    geneSize = 2                     # Start gene with static params
    # Compute gene size from architecture
    for i in range(len(hidden)):
        if i == 0:
            geneSize += hidden[i]*(inputs + 1)
        else:
            geneSize += hidden[i]*(hidden[i - 1] + 1)
    geneSize += outputs*(hidden[-1] + 1)

    # Parameter constraints (barriers)
    paramB = 10
    barriers = []

    for i in range(geneSize - 2):
        barriers.append([-paramB, paramB])  # Standard weights range
    barriers.append([0, np.pi/2])           # Angle limits
    barriers.append([0, 10])                # Speed limit

    mutationProbability = 0.5
    recombinationProbability = 0.1
    generations = 50
    population = 10

    # Initialize evolutionary algorithm
    vehicle = eas.EvolutionaryAlgorithm(
        fitnessFunction, geneSize, barriers,
        mutationProbability, recombinationProbability,
        generations, population
    )

    vehicle.run()

    testBV()


def runCC():
    # Neuroevolution architecture for CartPole
    inputs = 9
    hidden = [10]
    outputs = 2

    geneSize = 4                     # Start with special parameters
    # Compute network parameter count
    for i in range(len(hidden)):
        if i == 0:
            geneSize += hidden[i]*(inputs + 1)
        else:
            geneSize += hidden[i]*(hidden[i - 1] + 1)
    geneSize += outputs*(hidden[-1] + 1)

    # Parameter bounds
    paramB = 10
    barriers = []

    for i in range(geneSize - 4):
        barriers.append([-paramB, paramB])   # Normal weights

    # Special CartPole parameters with positive-only constraints
    barriers.append([1e-6, 25])
    barriers.append([1e-6, 10])
    barriers.append([1e-6, 10])
    barriers.append([1e-6, 100])

    mutationProbability = 0.5
    recombinationProbability = 0.1
    generations = 20
    population = 2

    # Run evolutionary algorithm
    problem = eas.EvolutionaryAlgorithm(
        classicProblem, geneSize, barriers,
        mutationProbability, recombinationProbability,
        generations, population
    )

    problem.run()

    testProblem()


# runNN() # Neural Network

# runBV() # Braitenberg Vehicle with NeuroEvolution

runCC() # Cartpole Problem with NeuroEvolution
