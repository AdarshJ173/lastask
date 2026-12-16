# Your model: a bias, integer weights, and a function that asks one question.
from lastask import decide

votes = [1, 1, -1, -1]      # the answers you would get, unknown in advance
receipt = decide(-1, [2, 8, -3, 1], ask=lambda i: votes[i])
print(receipt)
