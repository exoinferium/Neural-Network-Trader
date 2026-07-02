# -*- coding: utf-8 -*-


######################################
# neural network application
# Neural Network Trader.py
######################################

from NeuralNetwork import *

# normalize between 0 and 1
def normalize(x):
    z = [0] * len(x)
    minx = min(x)
    maxx = max(x)
    for i in range(len(x)):
        z[i] = (x[i] - minx) / (maxx - minx) * 1
    return z
    
# convert input into -1 0 1
def coder(x,noise):
     z = []
     
     for i in range(len(x)-1):
            
        diff = (x[i+1]-x[i])
            
        if(diff > noise):
             diff = 1
        elif(diff < -noise):
             diff = -1
        else:
            diff = 0
            
        z.append(diff)
     return z
                        
# buy sell hold  
# trend = second and last bar in chart
def calculateTargetValues(window,noise):
    
    # buy
    if window[-1] > window[1] + noise:
        return[1,0,0]        
    
    # sell
    elif window[-1] < window[1] - noise:
        return[0,1,0]
    
    # hold
    else:
        return [0,0,1]
        
# specify neural network
windowSize = 10
numInputs = windowSize
numHiddenA =  2 * windowSize + 1
numHiddenB = 2 * windowSize
numOutputs = 3
noise = .01
learning_rate = .01

# make neural network
dnn = NeuralNetwork()

# make layers using coder scaler, Sigmoid and Softmax activation
input = InputLayer(numInputs,coder,noise)
hiddenA = HiddenLayer(
     numInputs,numHiddenA,NeuralNetwork.Sigmoid,NeuralNetwork.DerivativeSigmoid)
hiddenB = HiddenLayer(
     numHiddenA,numHiddenB,NeuralNetwork.Sigmoid,NeuralNetwork.DerivativeSigmoid)
output = OutputLayer(
     numHiddenB,numOutputs,NeuralNetwork.Softmax,NeuralNetwork.DerivativeSoftmax)
   
# add layers    
dnn.addLayer(input)
dnn.addLayer(hiddenA)
dnn.addLayer(hiddenB)
dnn.addLayer(output)
    
# trade constants
BUY = 0
SELL = 1  
HOLD = 2
# trade limits
max_buys = 2
max_sells= 2

# read in prices from csv file
close=0;
popen=0
high=0
low=0

# track profit
profit = 0

# track errors
errors = []

# train
for i in range(10000):
    
    window = []    
    buys = []
    sells = []
    prices = []

    targets = []
    profit = 0
    
    normalized = []
    coded = []
    differented = []
    
    actual = []

    # read prices from file
    f = open('EUR_USDdaily.csv', newline='') 
    reader = csv.reader(f)
    
    # skip first row
    headers = next(f) 
    

    # for each row in file
    for row in reader:
        #print(row)
        close=float(row[1])
        popen=float(row[2])
        high=float(row[3])
        low=float(row[4])
        
        # Compute the percent of the upper shadow, 
        # lower shadow and body in base of sum 100%
        # error=CandlePatterns(high
        # use close price
        
        prices.append(close)
        window.append(close);
        
        # check for full window
        if len(window) > windowSize*2+1:
        
            window.pop(0)  # +1
            
            # get prediction
            yValues = dnn.ComputeOutputs(window[:windowSize+1])
            
            # calculate targets
            targetValues = calculateTargetValues(window,noise)
            #print("target",targetValues)   
            # store targets for plotting
            if(targetValues[0] == 1):
                targets.append(1)
            elif(targetValues[1] == 1):
                targets.append(-1)
            else:
                targets.append(0)
            
            # update weights
            error = dnn.backPropogation(
                input.outputs,yValues,targetValues,learning_rate)
            #print(targetValues,yValues, error)
        
        else:
            continue
        
        # get last price in window
        price = window[-1]
        #print("price:",price)
        
        # importing functools for reduce()
        # get index of greatest probability using reduce
        import functools
        x = functools.reduce(lambda a, b: a if a > b else b, yValues)
        index = yValues.index(x)
        
        # buy
        if(index == BUY):
            
            #print(yValues)
            actual.append(1)
            
            # close any sells
            for trade in sells:
                print("close sell",trade-price) 
                profit += trade-price
            sells = []
            
            # store buy
            if(len(buys)<max_buys):
                buys.append(price)
                print("open buy") 
                    
        # sell
        elif(index == SELL):
            
            #print(yValues
            actual.append(-1)
            
            # close any buys
            for trade in buys:
                print("close buy",price-trade) 
                profit += price-trade
            buys = []
            
            # store sell
            if(len(sells)<max_sells):
                sells.append(price)
                print("open sell") 
            
        #print("profit",profit)
        
        # hold
        else:
            
            #print(yValues)
            actual.append(0)
        
    
    # close file for this batch        
    f.close()
    
    # store error for plotting
    print(i,"error",error)
    errors.append(error)
    
    # close all buy orders
    for buy in buys:
        profit += price-buy
            
    # close all sell orders
    for sell in sells:
        profit += sell-price
   
    # print total profit
    print("total profit",profit*100)

# plot errors
plt.title("iteration: " + str(i))
plt.plot(errors)
plt.show()


# plot normalized, differented, targets and actual results
normalized = normalize(prices)
plt.plot(normalized)
plt.plot(differented)
plt.plot(targets)
plt.plot(actual)
plt.show()

