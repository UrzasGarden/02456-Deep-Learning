import torch
from src import model, generator, train_23

# parameters
hidUnits = 32
lmb_phs = 1e-5
lmb_ic = 1
eps = 1e-5

gen = generator.generate_dataset()
inputs, targets = gen.return_data()
inputs_val, targets_val = gen.return_data(mn=0.5, mx=1, amount=50)


def finite_difference_check(trainer):
    eps = 1e-5
    W1 = trainer.model.hidden_layer.weight
    with torch.no_grad():
        gd, gp, gi = trainer.data_gradients(), trainer.phys_gradients(), trainer.IC_gradients()
        analytic = gd[0] + trainer.lambda_phys * gp[0] + trainer.lambda_ic * gi[0]

        numeric = torch.zeros_like(W1)
        for i in range(W1.shape[0]):
            for j in range(W1.shape[1]):
                old = W1[i, j].item()
                W1[i, j] = old + eps
                L_plus = trainer.losses().item()
                W1[i, j] = old - eps
                L_minus = trainer.losses().item()
                W1[i, j] = old #returen our weight to before approx
                numeric[i, j] = (L_plus - L_minus) / (2 * eps)

    rel_err = (analytic - numeric).abs() / torch.maximum(analytic.abs(), numeric.abs()).clamp_min(1e-12)
    return analytic, numeric, rel_err

torch.manual_seed(0)
# do note we get a relative err of 1 if we dont do .double() [makes it float64]
# not sure but think it has something to do with the difference being much smaller than float32 allows 乁(ツ)ㄏ
net = model.simple_feed_forward(hiddenUnits=hidUnits).double()
trainer = train_23.Trainer(net, "cpu", inputs.double(), targets.double(), inputs_val.double(), targets_val.double(),lambda_phys=lmb_phs, lambda_ic=lmb_ic)
for name in ["x_data", "y_data", "x_phys", "x_ic"]:
    setattr(trainer, name, getattr(trainer, name).double())

analytic, numeric, rel_err = finite_difference_check(trainer)

print(f"\nFinite difference check of dL/dW1 ({hidUnits} hidden units)")
print(f"max relative error over all {rel_err.numel()} entries: {rel_err.max().item():.1e}")