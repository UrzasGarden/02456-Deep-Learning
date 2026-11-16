# task 2.3
For this we're tasked with designing a loss function that regularises the network using the physics of the system, i.e. the initial conditions and the equation which governs the behaviour of the harmonic oscillator (HO).  

$$\frac{d^2 x}{dt^2}+\frac{\mu}{m}\frac{dx}{dt}+\frac{k}{m}x=0,\quad x(0)=1 \text{ and }\frac{dx}{dt}(0)=0$$

The full loss function can be expressed as
$$\mathcal{L}=\mathcal{L}_{data}+\lambda_{phys}\mathcal{L}_{phys}+\lambda_{IC}\mathcal{L}_{IC}$$

where the $\lambda$ weights are used to balance how much each penalizes the model.

We can use our results from task 1, as for how we can express the derivatives of the layers.
$$x = \sum_i^M w_i^{(2)}\tanh\big(\sum^D_{k=1} w^{(1)}_ik t_k+b^{(1)}\big)+b^{(2)}$$  

$$\frac{dx}{dt}=\sum_{i=1}^M w_i^{(2)}w_i^{(1)}\Big(1-\tanh^2\big(\sum^D_{k=1} w^{(1)}_{ik} t_k+b^{(1)}\big)\Big)$$

$$\frac{d^2x}{dt^2}=-2\sum_{i=1}^M w_i^{(2)}(w_i^{(1)})^2\tanh\big(\sum^D_{k=1} w^{(1)}_{ik} t_k+b^{(1)}\big)\Big(1-\tanh^2\big(\sum^D_{k=1} w^{(1)}_{ik} t_k+b^{(1)}\big)\Big)$$

For simplicity,, we're going to refer to the term inside of the tanh function as $a_{ni} = w_{i}^{(1)}t_n+b^{(1)}$. We've dropped the sum, as we only have one input in our model
With these in hand we can design the loss function. We first need to take into account that the loss for the data and physics are the mean taken over all the losses for the individual inputs. This is to best determine what our mean error is.
$$\mathcal{L}_{data}=\frac{1}{N}\sum^N_{n=1}\Big(\sum^M_i \big[w_i^{(2)}\tanh(a_{ni})\big]+b^{(2)}-x_n\Big)^2$$

$$\mathcal{L}_{phys}=\frac{1}{N}\sum^N_{n=1}\Bigg(-2\sum_{i=1}^M w_i^{(2)}(w_i^{(1)})^2\tanh\big(a_{ni}\big)\Big(1-\tanh^2\big(a_{ni}\big)\Big) + \frac{\mu}{m} \sum_{i=1}^M w_i^{(2)}w_i^{(1)}\Big(1-\tanh^2\big(a_{ni}\big)\Big) + \frac{k}{m}\big[ \sum_i ^M w_i^{(2)}\tanh\big(a_{ni}\big)+b^{(2)}\big]\Bigg)^2$$

$$\mathcal{L}_{IC} =\sum^N_{n=1}\Bigg( \sum_i ^M w_i^{(2)}\tanh\big(a_{ni}\big)+b^{(2)} - 1\Bigg)^2 + \Bigg(\sum_{i=1}^M w_i^{(2)}w_i^{(1)}\Big(1-\tanh^2\big(a_{ni}\big)\Big) - 0\Bigg)^2$$

In code this can be expressed by these two functions from train_23.py
```python
    def model_derivatives(self,x):
        w1 = self.model.hidden_layer.weight
        b1 = self.model.hidden_layer.bias
        w2 = self.model.out.weight
        b2 = self.model.out.bias

        inside_tanh = x @ w1.T + b1
        tanh = torch.tanh(inside_tanh)
        term = 1 - tanh**2

        y = tanh @ w2.T + b2
        dy = (term * w1.T) @ w2.T

        d2y = -2*(term * tanh * w1.T**2) @ w2.T
        return y, dy, d2y

    def losses(self):
        #for task 2.3
        y_data, _, _ = self.model_derivatives(self.x_data)
        y_phys, dy_phys, d2y_phys = self.model_derivatives(self.x_phys)

        y_ic, dy_ic, _ = self.model_derivatives(self.x_ic)

        data = y_data - self.y_data
        L_data = (data**2).mean()

        phys = d2y_phys + (self.mu / self.m) * dy_phys + (self.k / self.m) * y_phys
        L_phys = (phys**2).mean()

        error_x0 = y_ic - self.x0
        error_dx0 = dy_ic - self.dx0
        L_ic = (error_x0**2 + error_dx0**2).sum()

        return L_data + self.lambda_phys*L_phys + self.lambda_ic*L_ic
```

Now for the parameter gradients, which can be expressed in the following way by evaluating at index 'k' which allows us to generalize - 
$$\frac{\partial\mathcal{L}_{data}}{\partial w_q^{(1)}} = \frac{2}{N}\sum^N_{n=1}\Bigg(\sum^M_i \big[w_i^{(2)}\tanh(a_{ni})\big]+b^{(2)}-t_n\Bigg)\tanh(a_{nq})$$
$$\frac{\partial\mathcal{L}_{data}}{\partial w_q^{(2)}} = \frac{2}{N}\sum^N_{n=1}\Bigg(\sum^M_i \big[w_i^{(2)}\tanh(a_{ni})\big]+b^{(2)}-t_n\Bigg)w^{(2)}_q t_n(1-\tanh^2(a_{nq}))$$


$$\frac{\partial\mathcal{L}_{phys}}{\partial w_q^{(2)}} = \frac{2}{N}\sum^N_{n=1}\Bigg(2\sum_{i=1}^M w_i^{(2)}(w_i^{(1)})^2\tanh\big(a_{ni}\big)\Big(1-\tanh^2\big(a_{ni}\big)\Big) + \frac{\mu}{m} \sum_{i=1}^M w_i^{(2)}w_i^{(1)}\Big(1-\tanh^2\big(a_{ni}\big)\Big) + \frac{k}{m} \sum_i ^M w_i^{(2)} \tanh\big(a_{ni}\big)+b^{(2)}\Bigg)\Bigg(-2w^{(1)}_q\tanh(a_{nq})(1-\tanh^2(a_{nq})+\frac{\mu}{m} w^{(1)}_q(1-\tanh^2(a_{nq})+\frac{k}{m}\tanh(a_{nq})\Bigg)$$

$$\frac{}{}$$





This is a bother to type out, so we need to do it for the two other, however theses are derived using the chain rule (e.g.)
$$\frac{\partial\mathcal{L}}{\partial\theta}=\sum^N_n\frac{\partial\mathcal{L}}{\partial e_n}\frac{\partial e_n}{\partial\theta}$$
where $e_n$ is often the term inside the parenthesis taken to the power of two
e.g. we could write $\mathcal{L}_{phys}$ as 
$$\mathcal{L}_{phys}=\frac{1}{N}\sum^N_{n=1} e_n^2$$
where in this case, $e_n = \Bigg(2\sum_{i=1}^M w_i^{(2)}(w_i^{(1)})^2\tanh\big(a_{ni}\big)\Big(1-\tanh^2\big(a_{ni}\big)\Big) + \frac{\mu}{m} \sum_{i=1}^M w_i^{(2)}w_i^{(1)}\Big(1-\tanh^2\big(a_{ni}\big)\Big) + \frac{k}{m} \sum_i ^M w_i^{(2)}\tanh\big(a_{ni}\big)+b^{(2)}\Bigg)$


```python
d
```

