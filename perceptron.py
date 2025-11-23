import numpy as np
import matplotlib.pyplot as plt

class Perceptron():

    def __init__(self, inputs, function):
        self.i = inputs                                  # Number of inputs to this neuron
        self.w = np.random.random(size = inputs)*2 - 1   # Weight 1
        self.b = np.random.random()*2 - 1                # Bias
        self.lr = np.random.random()                     # Learning Rate
        self.a = function                                # Activation Function

    def forward(self, X):
        y = np.dot(self.w, X) + self.b                   # Weighted sum + bias
        return self.a(y)                                 # Apply activation


class NeuralNet():
    def __init__(self, inputs, hidden, ouputs, function):
        self.i = inputs                                  # Number of input features
        self.h = hidden                                  # List specifying neurons per hidden layer
        self.o = ouputs                                  # Number of output neurons
        self.hls = []                                    # Hidden layer storage

        # Build hidden layers
        for i in range(len(self.h)):
            hl = []
            for j in range(self.h[i]):
                if i == 0:
                    hl.append(Perceptron(self.i, function))      # First hidden layer takes input size
                else:
                    hl.append(Perceptron(self.h[i-1], function)) # Others take previous layer size
            self.hls.append(hl)

        self.hos = []                                     # Hidden Outputs
        self.end = [Perceptron(self.h[-1], function) for i in range(self.o)]  # Output layer neurons
        self.output = [0 for i in range(self.o)]          # Final network output
        self.lr = 0.1                                     # Learning Rate

    def getParams(self):
        params = []
        # Extract all hidden layer weights and biases
        for hl in self.hls:
            for neuron in hl:
                w = np.array(neuron.w).flatten()
                params.extend([float(x) for x in w])      # Append weights
                params.append(float(neuron.b))            # Append bias

        # Extract output layer parameters
        for neuron in self.end:
            w = np.array(neuron.w).flatten()
            params.extend([float(x) for x in w])
            params.append(float(neuron.b))

        return params

    def setParams(self, gene):
        i = 0
        # Load parameters for hidden layers
        for hl in self.hls:
            for neuron in hl:
                w_vals = gene[i: i + neuron.i]             # Slice weights
                i += neuron.i
                neuron.w = np.array(w_vals, dtype=float)
                neuron.b = float(gene[i])                  # Set bias
                i += 1

        # Load output layer parameters
        for neuron in self.end:
            w_vals = gene[i: i + neuron.i]
            i += neuron.i
            neuron.w = np.array(w_vals, dtype=float)
            neuron.b = float(gene[i])
            i += 1


    def forward(self, X):
        ho = X                                           # Initial input to the network
        self.hos = []                                    # reset hidden outputs

        # Feed forward through hidden layers
        for hl in self.hls:
            ho = [neuron.forward(ho) for neuron in hl]   # Forward pass through each neuron
            self.hos.append(ho)

        # Feed forward through output layer
        for i in range(len(self.output)):
            self.output[i] = self.end[i].forward(self.hos[-1])

        return self.output
    
    def train(self, X, target):
        self.forward(X)                                  # Run forward pass first

        # Compute derivatives of output layer (sigmoid derivative)
        derivative = [self.output[i] * (1 - self.output[i]) for i in range(self.o)]  
        
        # Output layer error term
        errorOutput = [derivative[i] * (target[i] - self.output[i]) for i in range(self.o)]

        errors = []                                      # Will store error per hidden layer

        # Initialize recursion from output layer backward
        error = errorOutput
        w = np.array([self.end[i].w for i in range(self.o)])  # Collect output weights

        # Backpropagate through hidden layers
        for i in reversed(range(len(self.h))):
            d = np.array(self.hos[i])*(1 - np.array(self.hos[i]))  # Sigmoid derivative at hidden layer
            
            # Hidden layer error = derivative * weighted error from next layer
            errors.append(d * np.dot(w.T, np.array(error).flatten()))

            # Update weights depending on whether it's the first hidden layer
            if i == 0:
                # Inputs come directly from X
                for j in range(len(self.hls[i])):
                    self.hls[i][j].w += np.array(X)*errors[len(self.h) - 1 - i][j]*self.lr
                    self.hls[i][j].b += errors[len(self.h) - 1 - i][j]*self.lr

                w = np.zeros((len(self.hls[i]), self.i))  # Prepare next W matrix
            else:
                # Inputs come from previous hidden layer
                for j in range(len(self.hls[i])):
                    self.hls[i][j].w += np.array(self.hos[i - 1])*errors[len(self.h) - 1 - i][j]*self.lr
                    self.hls[i][j].b += errors[len(self.h) - 1 - i][j]*self.lr
                    
                w = np.zeros((len(self.hls[i]), len(self.hls[i - 1][0].w)))

            # Copy updated weights for next iteration of backprop
            for j in range(len(self.hls[i])):
                for k in range(len(self.hls[i][j].w)):
                    w[j][k] = self.hls[i][j].w[k]
            
            error = errors[len(self.h) - 1 - i]            # Move to next layer error
            
        # Update output layer weights and biases
        for i in range(self.o):
            self.end[i].w += np.array(self.hos[-1])*errorOutput[i]*self.lr
            self.end[i].b += errorOutput[i]*self.lr
        
        return np.mean(np.abs(errorOutput))               # Return training loss
    
    def visualize(self, dataset, target, density):
        # Visualization grid for decision boundary
        X = np.linspace(-1.05, 1.05, density)
        Y = np.linspace(-1.05, 1.05, density)
        output = np.zeros((density, density))

        # Evaluate NN over grid for plotting
        i = 0
        for x in X:
            j = 0
            for y in Y:
                output[i][j] = np.mean(self.forward([x, y]))  # Prediction strength
                j += 1
            i+= 1

        # Heatmap of decision regions
        plt.contourf(X, Y, output)
        plt.colorbar()
        plt.title(f"Learning rate: {self.lr}")
        plt.xlabel("X")
        plt.ylabel("Y")

        # Plot dataset points on top
        for i in range(len(dataset)):
            if target[i] == 1:
                plt.plot(dataset[i][0], dataset[i][1], 'wo')  # Class 1
            else:
                plt.plot(dataset[i][0], dataset[i][1], 'wx')  # Class 0

        plt.show()
