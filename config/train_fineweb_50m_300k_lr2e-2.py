out_dir = 'out-fineweb-50m-300k-lr2e-2-repro1'
dataset = 'fineweb_edu'
init_from = 'scratch'

wandb_log = True
wandb_project = 'fineweb-edu_pretrain'
wandb_run_name = '300k_50m_lr2e-2_repro1'
wandb_mode = 'offline'

n_layer = 16
n_head = 8
n_embd = 512
dropout = 0.0
bias = False

block_size = 4096
micro_batch = 4
gradient_accumulation_steps = 32

learning_rate = 2e-2
max_iters = 19209
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 960
lr_decay_iters = 19209
min_lr = 0.0

dtype = 'bfloat16'
compile = True

eval_interval = 1011
eval_iters = 200
keep_all_checkpoints = True
log_interval = 1
always_save_checkpoint = True
