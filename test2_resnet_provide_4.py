# 整条路线（7 步）

# 文件骨架 + 全局平均池化 ← 今天先做这个
# 残差块 forward（先只前向，验证形状链）
# 残差块 backward（用数值梯度验证）
# ResNet 容器（stem / stage / head + 参数量）
# 梯度收集 + 8 张图过拟合测试（检验反向是不是真对）
# 完整训练循环（数据、增强、学习率调度、每轮评估）
# test 只推理一次 + TTA + 存盘画图，跑全量

import os
import sys
import time
import numpy as np

Here=os.path.dirname(os.path.abspath(__file__))
from dataset.butterfly import load_butterfly
sys.path.insert(0,Here)

from simple_convnet import (Convolution,BatchNorm,Relu,Affine,Pooling,Dropout,Momentum,augment_batch,softmax,cross_entropy_error)

print('import ok')

class GlobalAvgPool:
    def forward(self,x):
        self.shape=x.shape
        return x.mean(axis=(2,3))

    def backward(self,dout):
        n,c,h,w=self.shape
        return (dout[:,:,None,None] * np.ones((1,1,h,w),dtype=dout.dtype))/(h*w)

class SoftmaxWithLoss:
    def __init__(self, eps=0.1):
        self.eps = eps
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t * (1.0 - self.eps) + self.eps / t.shape[1]
        self.y = softmax(x)
        return cross_entropy_error(self.y, self.t)

    def backward(self, dout=1):
        return (self.y - self.t) / self.t.shape[0]


class ResNet:
    def __init__(self,input_dim=(3,96,96),widths=(16,32,64),blocks=(2,2,2),num_classes=100,dtype=np.float32):
        c,h,w=input_dim
        self.input_dim=(c,h,w)
        self.num_classes=num_classes
        self.dtype=dtype
        self.params={}
        self.bn_layers={}
        self.grad_refs={}
        self.chain=[]

         # ---- stem：3×3 s2 + BN + ReLU + 2×2 maxpool ----
        self.stem_conv=_make_conv(self.params,'s',c,widths[0],3,2,1,dtype=dtype)
        self.stem_bn=_make_bn(self.params,'s_n',widths[0],dtype=dtype)
        self.stem_relu=Relu()
        self.pool=Pooling(2,2,2)
        self.chain=[self.stem_conv,self.stem_bn,self.stem_relu,self.pool]
        self.grad_refs['s']=(self.stem_conv,'w')
        self.grad_refs['s_n']=(self.stem_bn,'bn')
        self.bn_layers['s_n']=self.stem_bn
         # ---- 三个 stage，每个 stage 第一块下采样 ----
        cin=widths[0]
        for si in range(3):
            cout=widths[si]
            for bi in range(blocks[si]):
                stride=2 if (si>0 and bi==0) else 1
                base='b%d%d' %(si+1,bi+1)
                blk=BasicBlock(self.params,base,cin,cout,stride,dtype=dtype)
                self.chain.append(blk)
                self.grad_refs[base+'_c1']=(blk.conv1,'w')
                self.grad_refs[base+'_c2']=(blk.conv2,'w')
                self.grad_refs[base+'_n1']=(blk.bn1,'bn')
                self.grad_refs[base+'_n2']=(blk.bn2,'bn')
                self.bn_layers[base+'_n1']=blk.bn1
                self.bn_layers[base+'_n2']=blk.bn2
                if blk.use_proj:
                    self.grad_refs[base+'_p']=(blk.pconv,'w')
                    self.grad_refs[base+'_pn']=(blk.pbn,'bn')
                    self.bn_layers[base+'_pn']=blk.pbn
                cin=cout
        self.gap=GlobalAvgPool()
        self.chain.append(self.gap)
        fan_in=widths[-1]
        fc_w=(np.random.randn(fan_in,num_classes)*np.sqrt(2.0/fan_in)).astype(dtype)
        fc_b=np.zeros(num_classes,dtype=dtype)
        self.params['fc_w']=fc_w
        self.params['fc_b']=fc_b
        self.fc=Affine(fc_w,fc_b)
        self.last_layer=SoftmaxWithLoss()
        self.chain.append(self.fc)
        self.grad_refs['fc']=(self.fc,'w')
         # 自检：形状链不对的话，这里就炸，别等训练
        probe=self.predict(np.zeros((1,)+self.input_dim,dtype=dtype),training=False)
        assert probe.shape==(1,num_classes),'形状链不对：%s' %(probe.shape,)

    def predict(self,x,training=True):
        for layer in self.chain:
            if hasattr(layer,'training'):
                layer.training=training
            x=layer.forward(x)
        return x

    def loss(self,x,t):
        return self.last_layer.forward(self.predict(x,training=True),t)

    def gradient(self,x,t):
        self.loss(x,t)
        dout=self.last_layer.backward(1)
        for layer in reversed(self.chain):
               dout=layer.backward(dout)
               


        grads={}
        for base,(layer,kind) in self.grad_refs.items():
             if kind=='bn':
                grads[base+'_g']=layer.dgamma
                grads[base+'_bet']=layer.dbeta
             else:
                 grads[base+'_w']=layer.dw
                 grads[base+'_b']=layer.db
        for k in self.params:
            assert k in grads,'梯度缺失：%s' %(k,)
            assert grads[k] is not None,'梯度是None: %s' %k
            assert grads[k].shape==self.params[k].shape,'形状不对：%s' %(k,)
        return grads

    # def save(self,path):
    #     d={'p_'+k:v for k,v,in self.params.items()}
    #     for base,bn in self.bn_layers.items():
    #         d['r_'+base+'_mean']=bn.runninf_mean
    #         d['r_'+base+'_var']=bn.running_var
    #     d['meta_input']=np.array(self.input_dim,dtype=np.int32)
    #     d['meta_widths']=np.array(self.widths,dtype=np.int32)
    #     d['meta_classes']=np.array(self.num_classes,dtype=np.int32)
    #     np.savze_compressed(path,**d)
    # @classmethod

    # def load(cls,path):
    #     d=np.load(path)
    #     net=cls(input_dim=tuple(int(v) for v in d['meta_input']),
    #             widths=tuple(int(v) for v in d['meta_widths']),
    #             num_classes=int(d['meta_classes']))
    #     for k in net.params:
    #         net.params[k][...]

    # def save_params(self,path):
    #     np.savez(path,**self.params)

    # def load_params(self,path):
    #     params=np.load(path)
    #     for k in self.params:
    #         assert k in params,'参数缺失：%s' %(k,)

        

def _make_conv(params,base,cin,cout,k,stride,pad,dtype=np.float64):
    fan_in=cin*k*k
    w=(np.random.randn(cout,cin,k,k)*np.sqrt(2.0/fan_in)).astype(dtype) #he初始化##
    b=np.zeros(cout,dtype=dtype)
    params[base+'_w']=w
    params[base+'_b']=b
    return Convolution(w,b,stride,pad)

def _make_bn(params,base,ch,zero=False,dtype=np.float64):
    g=np.zeros(ch,dtype=dtype) if zero else np.ones(ch,dtype=dtype)
    be=np.zeros(ch,dtype=dtype)
    params[base+'_g']=g   ##base??##
    params[base+'_bet']=be
    return BatchNorm(g,be)

class BasicBlock:
    def __init__(self,params,base,cin,cout,stride=1,dtype=np.float64):
        self.training=False
        self.use_proj=(stride!=1) or (cin!=cout)

        self.conv1=_make_conv(params,base+'_c1',cin,cout,3,stride,1,dtype=dtype)
        self.bn1=_make_bn(params,base+'_n1',cout,dtype=dtype)
        self.relu1=Relu()

        self.conv2=_make_conv(params,base+'_c2',cout,cout,3,1,1,dtype=dtype)
        self.bn2=_make_bn(params,base+'_n2',cout,zero=True,dtype=dtype)
        self.relu2=Relu()

        if self.use_proj:
            self.pconv=_make_conv(params,base+'_p',cin,cout,1,stride,0,dtype=dtype)
            self.pbn=_make_bn(params,base+'_pn',cout,dtype=dtype)

    def forward(self,x):
        # BN 的模式要跟着块走：外层只会设置 block.training，
        # 不会自动递归到里面的 bn1/bn2
        self.bn1.training=self.training
        self.bn2.training=self.training
        if self.use_proj:
            self.pbn.training=self.training

        h=self.conv1.forward(x)
        h=self.bn1.forward(h)
        h=self.relu1.forward(h)
        h=self.conv2.forward(h)
        h=self.bn2.forward(h)

        s=self.pbn.forward(self.pconv.forward(x)) if self.use_proj else x
        return self.relu2.forward(h+s)


    def backward(self,dout):
           # 1) 先过最后的 ReLU：只保留 z>0 的位置
        #    copy 的原因：Relu.backward 会原地把 dout 置 0，
        #    而下面两条支路还要共用这个 d

        d=self.relu2.backward(dout.copy())

         # 2) 主路：BN2 -> conv2 -> ReLU1 -> BN1 -> conv1
        dh=self.bn2.backward(d)
        dh=self.conv2.backward(dh)
        dh=self.relu1.backward(dh)
        dh=self.bn1.backward(dh)
        dx_main=self.conv1.backward(dh)

        # 3) 短路：有投影就倒着走 pbn->pconv，没有就原样传回
        if self.use_proj:
            ds=self.pbn.backward(d)
            ds=self.pconv.backward(ds)
        else:
            ds=d

        return dx_main+ds

def _numgrad(f, arr, idx, eps=1e-6):
    old = arr[idx]
    arr[idx] = old + eps
    lp = f()
    arr[idx] = old - eps
    lm = f()
    arr[idx] = old
    return (lp - lm) / (2.0 * eps)


def check_block():
    rng = np.random.RandomState(0)
    params = {}
    blk = BasicBlock(params, 't', 4, 6, stride=2, dtype=np.float64)
    blk.training = True

    # 第二个 BN 的 gamma 初始是 0，主路梯度会恒为 0；检查前先全部设成 1
    for k in params:
        if k.endswith('_g'):
            params[k][...] = 1.0

    x = rng.randn(2, 4, 8, 8)
    R = rng.randn(2, 6, 4, 4)      # 假装这是上游传回来的 dout

    blk.forward(x)
    dx = blk.backward(R)

    grads = {
        'c1_w': (blk.conv1.dw, params['t_c1_w']),
        'c1_b': (blk.conv1.db, params['t_c1_b']),
        'c2_w': (blk.conv2.dw, params['t_c2_w']),
        'c2_b': (blk.conv2.db, params['t_c2_b']),
        'n1_g': (blk.bn1.dgamma, params['t_n1_g']),
        'n1_bet': (blk.bn1.dbeta, params['t_n1_bet']),
        'n2_g': (blk.bn2.dgamma, params['t_n2_g']),
        'n2_bet': (blk.bn2.dbeta, params['t_n2_bet']),
        'p_w': (blk.pconv.dw, params['t_p_w']),
        'p_b': (blk.pconv.db, params['t_p_b']),
        'pn_g': (blk.pbn.dgamma, params['t_pn_g']),
        'pn_bet': (blk.pbn.dbeta, params['t_pn_bet']),
    }
    print(sorted(params))

    def f():
        return float((blk.forward(x) * R).sum())

    worst = 0.0
    zero_skipped=0
    for name, (g, p) in grads.items():
        flat = p.reshape(-1)
        ana = g.reshape(-1)
        for idx in rng.choice(flat.size, size=min(3, flat.size), replace=False):
            num = _numgrad(f, flat, idx)
            if abs(num)<1e-7 and abs(ana[idx])<1e-7:
                zero_skipped+=1
                continue
            rel = abs(num - ana[idx]) / max(1e-8, abs(num) + abs(ana[idx]))
            worst = max(worst, rel)
            if rel > 1e-5:
                print('[FAIL] %-5s idx=%d num=%.6g ana=%.6g rel=%.2e'
                      % (name, idx, num, ana[idx], rel))

    # 顺便验一下对输入 x 的梯度：残差“相加”那条路对不对
    flat_x = x.reshape(-1)
    flat_dx = dx.reshape(-1)
    for idx in rng.choice(flat_x.size, size=3, replace=False):
        num = _numgrad(f, flat_x, idx)
        rel = abs(num - flat_dx[idx]) / max(1e-8, abs(num) + abs(flat_dx[idx]))
        worst = max(worst, rel)
        if rel > 1e-5:
            print('[FAIL] x  idx=%d num=%.6g ana=%.6g rel=%.2e'
                  % (idx, num, flat_dx[idx], rel))

    print('block worst relative error = %.2e' % worst)
    assert worst < 1e-5, '残差块反向不对'
    print('跳过 %d 个零梯度参数（BN 前的 bias）' % zero_skipped)
    print('残差块梯度检查通过')

# class Softmaxwithloss:
#     def __init__(self,eps=0.1):
#         self.x=eps
#         self.y=None
#         self.t=None

#     def forward(self,x,t):
#         self.t=t*(1.0-self.eps)+self.eps/t.shape[1]
#         self.y=softmax(x)
#         return cross_entropy_error(self.y,self.t)

#     def backward(self):
#         return (self.y-self.t)/self.y.shape[0]

def overfit_test(n=8, iters=200, lr=0.02):
    rng = np.random.RandomState(0)
    (x_train, t_train), _ = load_butterfly(normalize=True, one_hot_label=True,
                                           flatten=False, size=96)
    idx = rng.choice(len(x_train), n, replace=False)
    x, t = x_train[idx], t_train[idx]

    net = ResNet(num_classes=t.shape[1])
    net.last_layer.eps = 0.0       # 关掉平滑，loss 才能掉到 0 附近
    opt = Momentum(lr=lr, momentum=0.9)

    acc = 0.0
    for it in range(1, iters + 1):
        grads = net.gradient(x, t)
        opt.update(net.params, grads)

        if it == 1 or it % 20 == 0:
            logits = net.predict(x, training=False)
            loss = cross_entropy_error(softmax(logits), t)
            acc = float((logits.argmax(axis=1) == t.argmax(axis=1)).mean())
            print('iter %3d  loss=%.4f  acc=%.3f' % (it, loss, acc))

    assert acc >= 0.999, '8 张图都过拟合不了，反向/更新链路有问题'
    print('8 张图过拟合通过')


SIZE=96
BATCH=64
LR=0.04
WD=5e-4
CLIP=5.0
EPOCHS=1

def evaluate(net,x,t):
    loss_sum,correct=0.0,0
    for i in range(0,len(x),BATCH):
        xb,tb=x[i:i+BATCH],t[i:i+BATCH]
        p=softmax(net.predict(xb,training=False))
        loss_sum=loss_sum+cross_entropy_error(p,tb)*len(xb)
        correct+=int((p.argmax(axis=1)==tb.argmax(axis=1)).sum())
    return loss_sum/len(x),correct/len(x)

def main():
    np.random.seed(42)
    t_start=time.time()


    (x_train,t_train),(x_test,t_test)=load_butterfly(normalize=True,one_hot_label=True,flatten=False,size=SIZE)

    rng=np.random.RandomState(42)
    perm=rng.permutation(len(x_train))
    x_train,t_train=x_train[perm],t_train[perm]

    n_val=int(len(x_train)*0.2)
    x_val,t_val=x_train[:n_val],t_train[:n_val]
    x_train,t_train=x_train[n_val:],t_train[n_val:]

    net=ResNet(input_dim=(3,SIZE,SIZE),num_classes=t_train.shape[1])
    print('训练集 %d，验证集 %d，test %d' % (len(x_train), len(x_val), len(x_test)))
    print('参数 %d 个' % sum(v.size for v in net.params.values()))

    tr_loss,tr_acc=evaluate(net,x_train[:1000],t_train[:1000])
    va_loss,va_acc=evaluate(net,x_val,t_val)

    print('初始 train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f'
          % (tr_loss, tr_acc, va_loss, va_acc))
    print('载入+评估耗时 %.1f 秒' % (time.time() - t_start))

# ===== 训练循环写在下一段 =====

    opt=Momentum(lr=LR,momentum=0.9)
    iters=max(1,len(x_train)//BATCH)
    total=EPOCHS*iters
    warmup=min(300,max(1,total//10))
    print('每轮 %d iter，共 %d iter' % (iters, total))

    ep_list=[0]
    tr_loss_list,tr_acc_list=[tr_loss],[tr_acc]
    va_loss_list,va_acc_list=[va_loss],[va_acc]
    best_val=va_acc
    aug_rng=np.random.RandomState(178)
    step=0
    n_updates=0
    # print('实际更新次数:', n_updates)
    for ep in range(1,EPOCHS+1):
        t_ep=time.time()
        for _ in range(iters):
            # print('实际更新次数:', n_updates)
            if step<warmup:
               opt.lr=LR*(step+1)/warmup
            else:
                prog=(step-warmup)/max(1,total-warmup)
                opt.lr=0.5*LR*(1.0+np.cos(np.pi*prog))
            step+=1

            # 2) 采样 + 数据增强（xb 是副本，原地改不会污染训练集）
            idx=rng.randint(0,len(x_train),BATCH)
            xb,tb=x_train[idx],t_train[idx]
            augment_batch(xb,aug_rng)

            grads=net.gradient(xb,tb)

            for k in grads:
                if k.endswith('_w'):
                    grads[k]=grads[k]+WD*net.params[k]

            sq=0.0
            for g in grads.values():
                sq+=float(np.sum(g.astype(np.float64)**2))
            norm=float(np.sqrt(sq))
            if norm >CLIP:
                scale=CLIP/(norm+1e-12)
                for k in grads:
                    grads[k]=grads[k]*scale


            opt.update(net.params,grads)
            n_updates+=1

        tr_loss,tr_acc=evaluate(net,x_train[:1000],t_train[:1000])
        va_loss,va_acc=evaluate(net,x_val,t_val)
        best_val=max(best_val,va_acc)
        ep_list.append(ep)
        tr_loss_list.append(tr_loss)
        tr_acc_list.append(tr_acc)
        va_loss_list.append(va_loss)
        va_acc_list.append(va_acc)
        print('epoch %3d  train_loss=%.4f train_acc=%.4f | val_loss=%.4f '
              'val_acc=%.4f | lr=%.5f | %.1fs'
              % (ep, tr_loss, tr_acc, va_loss, va_acc, opt.lr,
                 time.time() - t_ep))
         # ===== test / 存盘 / 画曲线写在下一段 =====
        prob=np.zeros((len(x_test),t_test.shape[1]),dtype=np.float32)
        for i in range(0,len(x_test),BATCH):
            xb=x_test[i:i+BATCH]
            p1=softmax(net.predict(xb,training=False))
            p2=softmax(net.predict(np.ascontiguousarray(xb[:,:,:,::-1]),training=False))
            prob[i:i+BATCH]=0.5*(p1+p2)
        y_true=t_test.argmax(axis=1)
        y_pred=prob.argmax(axis=1)
        acc=float((y_true==y_pred).mean())
        print('test accuracy = %.4f（%d / %d），最佳 val = %.4f'
          % (acc, int((y_true == y_pred).sum()), len(y_true), best_val))
        print('总耗时 %.1f 分钟' % ((time.time() - t_start) / 60.0))

        ###画曲线###
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif']=['Microsoft YaHei', 'SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        fig,axes=plt.subplots(1,2,figsize=(11,4.2))
        ax=axes[0]
        ax.plot(ep_list,tr_loss_list,'o-',ms=4,label='train')
        ax.plot(ep_list,va_loss_list,'s--',ms=4,label='val')
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.set_title('loss随epoch变化')
        ax.legend()
        ax.grid(alpha=0.3)
        ax=axes[1]
        ax.plot(ep_list,tr_acc_list,'o-',ms=4,label='train')
        ax.plot(ep_list,va_acc_list,'s--',ms=4,label='val')
        ax.set_xlabel('epoch')
        ax.set_ylabel('accuracy')
        ax.set_title('accuracy随epoch变化')
        ax.set_ylim(0,1.0)
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(Here,'resnet_learning.png'),dpi=150)
        print('曲线已保存: resnet_learning_curve.png')
if __name__ == '__main__':
    main()