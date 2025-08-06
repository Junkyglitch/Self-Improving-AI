import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
from flask import Flask, request, jsonify
from flask_cors import CORS

''''
app = Flask(__name__)
CORS(app)
'''
class QuestionNet(nn.Module):
    def __init__ (self):
        self.types = ["math", "logic", "riddle"]

    def generate(self, difficulty):
        qtype = random.choice(self.types)
        if qtype == "math":
            a = random.uniform(1, difficulty)
            b = random.uniform(1, difficulty)
            return f"What is {a} + {b}?", a + b
        elif qtype == "logic":
            seq = [i for i in range(1, 4 + difficulty // 2)]
            missing = random.choice(seq)
            seq.remove(missing)
            return f"LOGIC: Sequence {seq} missing number?", missing
        elif qtype == "riddle":
            riddles = {
                "What has keys but can't open locks?": "keyboard",
                "What has a heart that doesn't beat?": "artichoke"
            }
            question = random.choice(list(riddles.keys()))
            return question, riddles[question]
            




class SolverNet(nn.Module):
    def __init__ (self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 8)

        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
class Evaluator:
    def __init__ (self, tolerance=0.2):
        self.tolerance = tolerance

    def evaluate(self, predicted, actual):
        if isinstance(actual , (int, float)):
            return abs(predicted - actual) < self.tolerance
        elif isinstance(actual, str):
            return predicted == actual
        return False
    
Qnet = QuestionNet()
Snet = SolverNet()
Enet = Evaluator()

optimizerS = optim.Adam(Snet.parameters(), lr=0.001)

difficulty = 5
epochs = 100
'''
@app.route("/ask", methods=["GET"])
def ask_question():
    global difficulty
    a = random.randint(1, difficulty)
    b = random.randint(1, difficulty)
    question = f"What is {a} + {b}?"
    return jsonify({"question": question})

@app.route("/answer", methods = ["POST"])
def solve_question():
    global difficulty
    data = request.json
    a, b = map(int, data["question"].split("+"))
    q_vector = torch.randn(1, 16)
    predicted = Snet(q_vector)
    actual = a + b
    loss = F.mse_loss(predicted, torch.tensor([[float(actual)]]))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    difficulty += 1
    return jsonify({"predicted": round(predicted.item(), 2), "actual" : actual, "difficulty": difficulty})
'''
for epoch in range(epochs):

   question, answer = Qnet.generate(difficulty)

   q_vector = torch.randn(1, 16)

   predicted_answer = Snet(q_vector.float())

   if isinstance(answer, (int, float)):
       target = torch.tensor([answer], dtype=torch.float32)
       loss = F.mse_loss(predicted_answer, target)
   else:
       target = torch.tensor([[0.0]])
       loss = F.mse_loss(predicted_answer, target)

   optimizerS.zero_grad()
   loss.backward()
   optimizerS.step()
   
   reward = Enet.evaluate(predicted_answer.item(), answer)
   if reward:
       difficulty += 1

   print(f"Epoch {epoch+1}, Question: {question}, Predicted: {predicted_answer.item()}, Actual: {answer}, Reward: {reward}")
   torch.save(Snet.state_dict(), "solver_net.pth")  # Save model after each epoch
'''
if __name__ == "__main__":
    app.run(debug=True)
'''