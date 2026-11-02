import numpy as np
m = 1
mu = 5
k = 100

# Formulas
delta = mu/(2*m)
omega_0 = np.sqrt(k)
omega = np.sqrt(omega_0**2-delta**2)

phi = 1/(np.tan(-delta/omega))
A = 1/(2*np.cos(phi))


def closed_form(t):
    return np.exp(-delta*t)*2*A*np.cos(phi+omega*t)

t = np.linspace(0,0.5,10)

numbers = closed_form(t)
print(numbers)