import numpy as np
import sys,os
sys.path.append(os.pardir)
from dataset.butterfly import load_butterfly
from collections import OrderedDict
from PIL import Image

from my_im2col import im2col,col2im
import time
from simple_convnet import save_network   # 训练过程中保存验证集最佳权重

# 固定全局随机种子：权重初始化（np.random.randn）、batch 抽样（np.random.choice）、
# Dropout（np.random.rand）都走这条全局随机流。
# 数据打乱用的是独立 RandomState(42)，数据增强用的是 RandomState(178)，本身已固定。
np.random.seed(42)

# ---- 可选：把卷积放到 GPU 上算（环境变量 BUTTERFLY_CUDA=1 时启用）----
try:
    from cuda_conv_nchw import CudaConvolution, cuda_conv_available
    _USE_CUDA_CONV = (os.environ.get("BUTTERFLY_CUDA", "0") == "1"
                      and cuda_conv_available())
except Exception:
    CudaConvolution = None
    _USE_CUDA_CONV = False


t_start=time.perf_counter()

def affine(w,b,x):
     ##负责算输出的矩阵神经##
    a=np.dot(x,w)+b
    return a

def relu(x):
    ##激活函数，小于等于0的自动抛弃
    return np.maximum(0,x)

def softmax(x):
    ##输出函数，将输出值压缩到0-1之间，并且保证输出和为1，用于分类问题##
    if x.ndim==2:
        x=x-np.max(x,axis=1,keepdims=True)
        return np.exp(x)/np.sum(np.exp(x),axis=1,keepdims=True)
    x=x-np.max(x)
    return np.exp(x)/np.sum(np.exp(x))

def cross_entropy_error(y,t):
    ##计算误差，用于反向传播##
    ##存在onehot##
    delta=1e-7

    return -np.sum(t*np.log(y+delta))/y.shape[0]


def Accuracy(y,t):
    ##计算正确率，用于评估效果##
    ##存在onehot##
    y=np.argmax(y,axis=1)
    t=np.argmax(t,axis=1)
    accuracy=np.sum(y==t)/float(t.size)

    return accuracy

def resize_pil(img,out_h,out_w):
    arr=(np.clip(img,0.0,1.0).transpose(1,2,0)*255.0).astype(np.uint8) 
    pil=Image.fromarray(arr)
    pil=pil.resize((out_w,out_h),resample=Image.BILINEAR) ##注意为输入宽高##
    out=np.asarray(pil,dtype=np.float32).transpose(2,0,1)/255.0
    return out.astype(np.float32)


def  random_resized_crop(img,rng,scale=(0.7,1.0),ratio=(0.8,1.25)):##ratio是宽高比##
     C,H,W=img.shape # ##保证种子的统一，保证每次随机出来的都是合法的##
     area=H*W
     for _ in range(10):
         target=area*rng.uniform(*scale)
         r=rng.uniform(*ratio)
         ch=int(round(np.sqrt(target*r)))
         cw=int(round(np.sqrt(target/r)))
         if 16<=ch<=H and 16<=cw<=W:
             y0=rng.randint(0,H-ch+1)
             x0=rng.randint(0,W-cw+1)
             return resize_pil(img[:,y0:y0+ch,x0:x0+cw],H,W)
     return img
def augment_batch(x,rng):
    N,C,H,W=x.shape

    for k in range(N):
        ##每一个数据都要做处理##
        if rng.rand()<0.5:
            ##随机裁剪缩放## 
            x[k]=random_resized_crop(x[k],rng)

        if rng.rand() <0.5:

            #水平翻转##
            x[k]=x[k][:,:,::-1]
        if rng.rand() <0.5:
            ##移动##
            pad=8##沿用旧 64×64 输入时的配置；输入已改为 96×96，但提交权重是用 pad=8 训练的，保持一致##
            xp=np.pad(x[k],((0,0),(pad,pad),(pad,pad)),mode="reflect")
            dy=rng.randint(0,2*pad+1)
            dx=rng.randint(0,2*pad+1)
            ##randint生成随机数，第一个参数为最小值，第二个参数为最大值,左闭右开##
            x[k]=xp[:,dy:dy+H,dx:dx+W]

        if rng.rand() <0.5: ##亮度抖动##
                x[k]=x[k]*rng.uniform(0.85,1.15)

        if rng.rand() <0.3: ##随机擦除##
            ##已经有了随机裁剪缩放，所以随机擦除的值无需过大##
            area=H*W
            for _ in range(10): ##尝试10次，寻找合法宽高比##
                target=area*rng.uniform(0.02,0.20)
                ratio=rng.uniform(0.3,3.3)
                ch=int(round(np.sqrt(target*ratio)))
                cw=int(round(np.sqrt(target/ratio)))
                if ch>=1 and cw>=1 and ch<=H and cw<=W:
                    cy=rng.randint(0,H-ch+1)
                    cx=rng.randint(0,W-cw+1)
                    ##用随机像素填充，避免纯黑块成为“捷径特征”##
                    ##自然图像更推荐随机像素填充，因为自然图像中纯黑块较少##
                x[k,:,cy:cy+ch,cx:cx+cw]=rng.rand(C,ch,cw)
                break
def eval_split(x, t):
    loss_sum, correct, n = 0.0, 0, 0
    for start in range(0, len(x), batch_size):
        xb, tb = x[start:start + batch_size], t[start:start + batch_size]
        logits = network.predict(xb)                 # 默认 training=False
        loss_sum += cross_entropy_error(softmax(logits), tb) * len(xb)
        correct += int(np.sum(np.argmax(logits, axis=1) == np.argmax(tb, axis=1)))
        n += len(xb)
    return loss_sum / n, correct / n

class Affine:
    ##神经类，包含前向与反向传播##
    def __init__(self,w,b):
        ##初始化参数，需包含权重与偏置##
        self.w=w
        self.b=b
        self.x=None
        self.dw=None
        self.db=None

    def forward(self,x):
        ##正向传播，同时保存x和x_shape用于反向传播##
        self.x=x
        self.x_shape=x.shape
        self.x=x.reshape(self.x.shape[0],-1)
        out=affine(self.w,self.b,self.x)

        return out

    def backward(self,dout):
        ##反向传播##
        dx=np.dot(dout,self.w.T) 
        self.dw=np.dot(self.x.T,dout)
        self.db=np.sum(dout,axis=0) ##求和，因为每个神经元都被偏置影响，所以需要把他们的倒数求和##
        dx=dx.reshape(self.x_shape)##从2D变回4D##

        return dx

class Relu:
    def __init__(self):
        self.mask=None

    def forward(self,x):
        self.mask=(x<=0)
        out=x.copy()  ##防止污染数据集##
        out[self.mask]=0

        return out

    def backward(self,dout):
        dout[self.mask]=0 ##前向传播时小于0的反向传播时为0##
        dx=dout

        return dx

class Softmaxwithloss:
    ##计算损失函数，同时把得出的分数按占比压缩到0-1之间，大小关系保持不变##
    def __init__(self,eps=0.1):
        self.loss=None
        self.y=None
        self.t=None
        self.eps=eps          ##平滑系数：0.1 表示正确类只保留 90% 的硬目标##

    def forward(self,x,t):
        ##把 one-hot 的 t 变成软标签：正确类 (1-eps)，其余类 eps/K##
        ##形状不变，backward 直接复用 self.t，其它层完全不用改。##
        self.t=t*(1.0-self.eps)+self.eps/t.shape[1]
        self.y=softmax(x)
        self.loss=cross_entropy_error(self.y,self.t)

        return self.loss

    def backward(self,dout=1):
        batch_size=self.t.shape[0]
        dx=(self.y-self.t)/batch_size

        return dx




class Convolution:
    ##卷积类，包含前向与反向传播##
    def __init__(self,w,b,stride,pad):
        self.w=w
        self.b=b
        self.stride=stride
        self.pad=pad
        self.db=None
        self.dw=None
        self.col=None
        self.col_w=None
        self.x=None

    def forward(self,x):
        FN,C,FH,FW=self.w.shape
        N,C,H,W=x.shape

        out_h=int(1+(H+2*self.pad-FH)/self.stride) ##计算卷积后的高##
        out_w=int(1+(W+2*self.pad-FW)/self.stride)  ##计算卷积后的宽##

        col=im2col(x,FH,FW,self.stride,self.pad) ##将输入数据从四维展开成二维，神经层只能进行二维矩阵的运算##
        self.x=x
        self.col=col
        col_w=self.w.reshape(FN,-1).T  
        self.col_w=col_w
        out=affine(col_w,self.b,col)

        out=out.reshape(N,out_h,out_w,-1).transpose(0,3,1,2) 
         ##out的形状为（n*oh*ow,FN),直接reshape形状对了，但是里面的数据不对
        return out

    def backward(self,dout):
        FN,C,FH,FW=self.w.shape
        dout=dout.transpose(0,2,3,1).reshape(-1,FN)

        self.db=np.sum(dout,axis=0)
        self.dw=np.dot(self.col.T,dout).T.reshape(FN,C,FH,FW)
        dcol=np.dot(dout,self.col_w.T)
        dx=col2im(dcol,self.x.shape,FH,FW,self.stride,self.pad)

        return dx

class Pooling:
    ##池化层，包含前向与反向传播##
    def __init__(self,pool_h,pool_w,stride,pad=0):
        self.pool_h=pool_h
        self.pool_w=pool_w
        self.stride=stride
        self.pad=pad
        self.argmax=None  
        self.x=None

    def forward(self,x):
        self.x=x
        N,C,H,W=x.shape
       ##im2colim2col：把每个滑动窗口拉成一行，
       # 让卷积变成 (N·OH·OW, C·FH·FW) @ (C·FH·FW, FN) 的矩阵乘；
        out_h=int(1+(H-self.pool_h)/self.stride) 
        out_w=int(1+(W-self.pool_w)/self.stride) 
        col=im2col(x,self.pool_h,self.pool_w,self.stride,self.pad)
        col=col.reshape(-1,self.pool_h*self.pool_w) ##防止某个通道的最大值被其他通道的最大值覆盖，把通道拆开##  
        self.argmax=np.argmax(col,axis=1)
        out=np.max(col,axis=1)
        out=out.reshape(N,out_h,out_w,C).transpose(0,3,1,2) ##im2后通道值交替，防止交替，搞错特征值##
        return out

    def backward(self,dout):
          dout=dout.transpose(0,2,3,1)
          pool_size=self.pool_h*self.pool_w
          dmax=np.zeros((dout.size,pool_size),dtype=dout.dtype) ##不增加的话，就只有前向是32，反向为64
          dmax[np.arange(len(self.argmax)),self.argmax.flatten()]=dout.flatten()
          dmax=dmax.reshape(dout.shape+(pool_size,)) ##将dmax从四维变成五维，做元组相加，即(n,h,w,c,p)##
          dcol=dmax.reshape(dmax.shape[0]*dmax.shape[1]*dmax.shape[2],-1)
          dx=col2im(dcol,self.x.shape,self.pool_h,self.pool_w,self.stride,self.pad)
          ###若直接用dx[n,c,y,x]会导致原本累加的梯度消失##
          return dx


class BatchNorm:
    ##批归一化，防止梯度消失，同时可以让数据更集中，加快收敛##
    def __init__(self,gamma,beta,momentum=0.9,eps=1e-5):
        ##eps防止除以0的出现##
        self.gamma=gamma
        self.beta=beta
        self.momentum=momentum
        self.eps=eps
        self.running_mean=np.zeros_like(gamma)     
        self.running_var=np.ones_like(gamma)        
        self.training=False
        self.dgamma=None
        self.dbeta=None

    def forward(self,x):
        N,C,H,W=x.shape
        if self.training:
            m=x.mean(axis=(0,2,3))  #计算当前批的均值#
            v=x.var(axis=(0,2,3))    #计算当前批的方差##
            self.inv_std=1.0/np.sqrt(v+self.eps)
            self.xhat=(x-m.reshape(1,C,1,1))*self.inv_std.reshape(1,C,1,1)  ##xhat为x-均值除以方差##
            self.running_mean=self.momentum*self.running_mean+(1-self.momentum)*m
            self.running_var=self.momentum*self.running_var+(1-self.momentum)*v*N/(N-1) ##把v从平均偏低(n-1)/n拉回到v##
        else:  
            self.xhat=(x-self.running_mean.reshape(1,C,1,1))/np.sqrt(self.running_var.reshape(1,C,1,1)+self.eps)

        return self.gamma.reshape(1,C,1,1)*self.xhat+self.beta.reshape(1,C,1,1)

    def backward(self,dout):
        N=dout.shape[0]*dout.shape[2]*dout.shape[3]  ##N为每个通道的元素数##
        self.dgamma=(dout*self.xhat).sum(axis=(0,2,3))
        self.dbeta=dout.sum(axis=(0,2,3))
        dxhat=dout*self.gamma.reshape(1,-1,1,1)
        ##xhat=(x-miu)/alpha##
        dx=(self.inv_std.reshape(1,-1,1,1)/N)*(N*dxhat-dxhat.sum(axis=(0,2,3)).reshape(1,-1,1,1)
        -self.xhat*(dxhat*self.xhat).sum(axis=(0,2,3)).reshape(1,-1,1,1))  ##****####
        return dx

class BatchNorm1D:
    def __init__(self,gamma,beta,momentum=0.9,eps=1e-5):
        self.gamma=gamma                
        self.beta=beta                   
        self.momentum=momentum           
        self.eps=eps                     
        self.running_mean=np.zeros_like(gamma)   ##推理阶段用的滑动均值##
        self.running_var=np.ones_like(gamma)     ##推理阶段用的滑动方差##
        self.training=False              ##predict(training=...) 会自动切换##
        self.dgamma=None
        self.dbeta=None

    def forward(self,x):
        N,C=x.shape
        if self.training:
            m=x.mean(axis=0)             ##每个特征在 batch 上的均值##
            v=x.var(axis=0)              ##每个特征在 batch 上的方差##
            self.inv_std=1.0/np.sqrt(v+self.eps)
            self.xhat=(x-m)*self.inv_std ##标准化结果，反向传播要用##
            ##滑动统计量：推理时没有 batch，只能靠训练积累的均值和方差##
            self.running_mean=self.momentum*self.running_mean+(1-self.momentum)*m
            self.running_var=self.momentum*self.running_var+(1-self.momentum)*v*N/(N-1)
        else:
            ##推理模式：用滑动统计量，保证单张图或小 batch 也稳定##
            self.xhat=(x-self.running_mean)/np.sqrt(self.running_var+self.eps)
        return self.gamma*self.xhat+self.beta

    def backward(self,dout):
        N=dout.shape[0]
        self.dgamma=(dout*self.xhat).sum(axis=0)   ##gamma 的梯度##
        self.dbeta=dout.sum(axis=0)                ##beta 的梯度##
        dxhat=dout*self.gamma
        ##标准 BN 反向公式：减去均值项和方差项，再把梯度传回上一层##
        dx=(self.inv_std/N)*(N*dxhat-dxhat.sum(axis=0)
                             -self.xhat*(dxhat*self.xhat).sum(axis=0))
        return dx


class Dropout:
    ##防止过拟合，随机丢弃部分神经元##
      def __init__(self,ratio=0.3):
          self.ratio=ratio
          self.mask=None   
          self.training=False

      def forward(self,x):
          if (not self.training) or (self.ratio==0):
              self.mask=None
              return x
          self.mask=(np.random.rand(*x.shape)>self.ratio).astype(x.dtype)/(1.0-self.ratio)  
         
          return x*self.mask

      def backward(self,dout):
          if self.mask is None:
              return dout
          return dout*self.mask


class Momentum:
    ##用动量式，可以加快梯度下降的速度，防止陷入局部最优解##
    ##用动量式与bn配合效果更好##
    def __init__(self,lr,momentum=0.9): 
        self.lr=lr
        self.momentum=momentum
        self.v=None

    def update(self,params,grads):
        if self.v is None:
            self.v={}
            for key,val in params.items(): 
                self.v[key]=np.zeros_like(val)

        for key in params.keys(): ##更新权重##
            self.v[key]=self.momentum*self.v[key]-self.lr*grads[key]
            params[key]+=self.v[key]

            ##原地优化，无需return##

        
class  SimpleConvNet:
    
    def __init__(self,input_dim=(3,96,96),conv_param={'filter_num':24,'filter_size':3,'pad':1,'stride':1},
                 hidden_size=100,output_size=100):
        filter_num=conv_param['filter_num']
        filter_size=conv_param['filter_size']
        filter_pad=conv_param['pad']
        filter_stride=conv_param['stride']
        input_size=input_dim[1]
        conv1_size=int(input_size-filter_size+2*filter_pad)//filter_stride+1
        pool1_size=int(conv1_size/2)
        conv2_size=int(pool1_size-filter_size+2*filter_pad)//filter_stride+1          
        pool2_size=int(conv2_size/2)  
        conv3_size=int(pool2_size-filter_size+2*filter_pad)//filter_stride+1
        pool3_size=int(conv3_size/2)
        pool_output_size=int(filter_num*pool3_size*pool3_size) 
        self.params={}
       
        ##xavier初始化-->1/√n##
        ##relu权重初始化-->sqrt.(2.0/n)##
        fan_in=input_dim[0]*filter_size*filter_size  
        self.params['w1']=np.random.randn(filter_num,input_dim[0],
                                        filter_size,filter_size)*np.sqrt(2.0/fan_in)
        self.params['b1']=np.zeros(filter_num)
        fan_in_1=filter_num*filter_size*filter_size
        self.params['w2']=np.random.randn(filter_num,filter_num, 
                                        filter_size,filter_size)*np.sqrt(2.0/fan_in_1) ##卷积权重初始化##
        self.params['b2']=np.zeros(filter_num)
        self.params['w3']=np.random.randn(filter_num,filter_num,filter_size,filter_size)*np.sqrt(2.0/fan_in_1).astype(np.float32)
        self.params['b3']=np.zeros(filter_num)
        fan_in_4=pool_output_size
        self.params['w4']=np.random.randn(pool_output_size,hidden_size)*np.sqrt(2.0/fan_in_4)  
        self.params['b4']=np.zeros(hidden_size)
        fan_in_5=hidden_size
        self.params['w5']=np.random.randn(hidden_size,output_size)*np.sqrt(1.0/fan_in_5) ##后无激活函数，用 1.0 而不是 2.0
        self.params['b5']=np.zeros(output_size)
        self.params['g1']=np.ones(filter_num,dtype=np.float32)
        self.params['bet1']=np.zeros(filter_num,dtype=np.float32)
        self.params['g2']=np.ones(filter_num,dtype=np.float32)
        self.params['bet2']=np.zeros(filter_num,dtype=np.float32)
        self.params['g3']=np.ones(filter_num,dtype=np.float32)
        self.params['bet3']=np.zeros(filter_num,dtype=np.float32)
        
        self.params['g4']=np.ones(hidden_size,dtype=np.float32)
        self.params['bet4']=np.zeros(hidden_size,dtype=np.float32)
        ##统一成 float32：必须在建 layers 之前做，否则层里存的还是旧数组##
        for k_1 in self.params:
            self.params[k_1]=self.params[k_1].astype(np.float32)

        ConvCls = CudaConvolution if _USE_CUDA_CONV else Convolution
        if _USE_CUDA_CONV:
            print("使用 CUDA 卷积加速")
        self.layers=OrderedDict()
        ##按顺序计入特殊字典，方便后续可按顺序调用##  ##卷积层、池化层、全连接层、激活层、损失层##
        self.layers['Conv1']=ConvCls(self.params['w1'],self.params['b1'],conv_param['stride'],conv_param['pad'])
        self.layers['BN1']=BatchNorm(self.params['g1'],self.params['bet1'])
        self.layers['Relu1']=Relu()
        self.layers['Pool1']=Pooling(pool_h=2,pool_w=2,stride=2)
        ##卷积层不使用dropout，全连接层使用##
        self.layers['Conv2']=ConvCls(self.params['w2'],self.params['b2'],conv_param['stride'],conv_param['pad'])
        self.layers['BN2']=BatchNorm(self.params['g2'],self.params['bet2'])
        self.layers['Relu2']=Relu()
        self.layers['Pool2']=Pooling(pool_h=2,pool_w=2,stride=2)
       
        self.layers['Conv3']=ConvCls(self.params['w3'],self.params['b3'],conv_param['stride'],conv_param['pad'])
        self.layers['BN3']=BatchNorm(self.params['g3'],self.params['bet3'])
        self.layers['Relu3']=Relu()
        self.layers['Pool3']=Pooling(pool_h=2,pool_w=2,stride=2)
       
        self.layers['Affine1']=Affine(self.params['w4'],self.params['b4']) 
       
        self.layers['BN4']=BatchNorm1D(self.params['g4'],self.params['bet4'])
        self.layers['Relu4']=Relu()
        self.layers['Dropout1']=Dropout(0.5)
        self.layers['Affine2']=Affine(self.params['w5'],self.params['b5'])
        self.last_layer=Softmaxwithloss()
    
    def predict(self,x,training=False):
        for layer in self.layers.values():
            if hasattr(layer,'training'):
                 layer.training=training
            x=layer.forward(x)

        return x

    def loss(self,x,t):
        y=self.predict(x,training=True)
        return self.last_layer.forward(y,t)

     ###正确率的位置##
    def accuracy(self,x,t,batch_size=100):
       
        if t.ndim!=1:##t不是onehot标签##
            t=np.argmax(t,axis=1)
        acc=0.0
        for i in range(0,len(x),batch_size):
            y=np.argmax(self.predict(x[i:i+batch_size]),axis=1)
            acc+=np.sum(y==t[i:i+batch_size])
        return   acc/(len(x))

    def gradient(self,x,t):
        self.loss(x,t)

        dout=1
        dout=self.last_layer.backward(dout)

        layers=list(self.layers.values())
        layers.reverse()##反转，按反向顺序调用##
        for layer in layers:
            dout=layer.backward(dout)
            ##逐层用反向传播计算梯度值##

        grads={}  
        grads['w1']=self.layers['Conv1'].dw
        grads['b1']=self.layers['Conv1'].db
        grads['w2']=self.layers['Conv2'].dw
        grads['b2']=self.layers['Conv2'].db
        grads['w3']=self.layers['Conv3'].dw
        grads['b3']=self.layers['Conv3'].db
        grads['w4']=self.layers['Affine1'].dw
        grads['b4']=self.layers['Affine1'].db
        grads['w5']=self.layers['Affine2'].dw
        grads['b5']=self.layers['Affine2'].db
        grads['g1']=self.layers['BN1'].dgamma
        grads['bet1']=self.layers['BN1'].dbeta
        grads['g2']=self.layers['BN2'].dgamma
        grads['bet2']=self.layers['BN2'].dbeta
        grads['g3']=self.layers['BN3'].dgamma
        grads['bet3']=self.layers['BN3'].dbeta
        grads['g4']=self.layers['BN4'].dgamma
        grads['bet4']=self.layers['BN4'].dbeta

        return grads

(x_train,t_train),(x_test,t_test)=load_butterfly(normalize=True,one_hot_label=True,flatten=False,size=96)
rng=np.random.RandomState(42) ##打乱训练数据##
perm=rng.permutation(len(x_train))
x_train,t_train=x_train[perm],t_train[perm]
# np.random.* 背后是一条隐藏的全局 RandomState，任何一处调用都会推进它。

# 用 RandomState(42) 单独建一条流，就与别人无关了——这是它最大的价值
validation_rate=0.2  ##分割训练数组，分为训练集和验证集##
validation_num=int(x_train.shape[0]*validation_rate)
x_val=x_train[:validation_num]
t_val=t_train[:validation_num]
x_train=x_train[validation_num:]
t_train=t_train[validation_num:]
train_size=x_train.shape[0]
batch_size=64
iter_per_epoch=max(int(train_size/batch_size),1)
iter_nums=4000
network=SimpleConvNet()
optimizer=Momentum(lr=0.03,momentum=0.9)  
train_acc_list=[]
val_acc_list=[]
train_loss_list=[]
val_loss_list=[]
epoch_list=[]
##增强数据##
aug_rng=np.random.RandomState(178)

# 按验证集保存最佳权重：val_acc 创新高就覆盖保存
BEST_CKPT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"test2_best_val.npz")
best_val_acc=-1.0


print("正在运行:", __file__)
print("程序已开始")
t_last=time.perf_counter()
for i in range(iter_nums):  
           batch_mask=np.random.choice(train_size,batch_size)

           x_batch=(x_train[batch_mask])  
           augment_batch(x_batch,aug_rng) ##原地修改
           t_batch=(t_train[batch_mask])
           grads=network.gradient(x_batch,t_batch)
           ep=i/iter_per_epoch
           if i<200:
               optimizer.lr=0.04*(i+1)/200
           else:
               progress=(i-200)/max(1,iter_nums-200)
               optimizer.lr=0.04*0.5*(1+np.cos(np.pi*progress)) 
           for k in('w1','w2','w3','w4','w5'):
               grads[k]=grads[k]+5e-4*network.params[k]
           total=0.0
           for k in grads:
               total+=float((grads[k]**2).sum())
           norm=np.sqrt(total)
           if norm>5.0:
               for k in grads:
                   grads[k]=grads[k]*(5.0/(norm+1e-12))    
           optimizer.update(network.params,grads) ##原地优化，无需赋值##
           if i%iter_per_epoch==0:
               epoch_list.append(i/iter_per_epoch)
               train_loss,train_acc=eval_split(x_train[:1000],t_train[:1000])  ##一次前向同时拿到 loss 和 acc##
               val_loss,val_acc=eval_split(x_val,t_val) 
               train_acc_list.append(train_acc)
               val_acc_list.append(val_acc)
               train_loss_list.append(train_loss)
               val_loss_list.append(val_loss)
               print(train_acc,val_acc)
               if val_acc > best_val_acc:
                   best_val_acc = val_acc
                   save_network(network, BEST_CKPT)
                   print("  -> 新的最佳 val_acc=%.4f，已保存 %s" % (val_acc, BEST_CKPT))
           if i%iter_per_epoch==0:
               now=time.perf_counter()
               print(i,"train_loss=%.3f" % train_loss,"val_loss=%.3f" %val_loss,"grad_norm=%.2f" %norm,"lr=%.4f" %optimizer.lr)
               t_tetime=now-t_last
               print("一个epoch耗时%.1f秒"%t_tetime)
               t_last=now
## 训练结束时再评估一次最终模型（短迭代时循环里可能只在 i=0 评估过）
final_val_loss, final_val_acc = eval_split(x_val, t_val)
if final_val_acc > best_val_acc:
    best_val_acc = final_val_acc
    save_network(network, BEST_CKPT)
    print("  -> 训练结束：最终模型 val_acc=%.4f，刷新最佳，已保存" % final_val_acc)
print("程序已结束")

# 若训练过程中保存过验证集最佳权重，这里加载回来，后面的 test 评估用最佳模型
if os.path.exists(BEST_CKPT):
    _d = np.load(BEST_CKPT)
    for k in network.params:
        network.params[k][...] = _d["p." + k]
    for _name in ("BN1", "BN2", "BN3", "BN4"):
        _layer = network.layers[_name]
        _layer.running_mean[...] = _d["r." + _name + ".mean"]
        _layer.running_var[...] = _d["r." + _name + ".var"]
    print("已加载验证集最佳权重（val_acc=%.4f）用于最终 test 评估" % best_val_acc)


### ===== 训练结束后：保存曲线 + test 准确率和混淆矩阵（赛题基础要求 5） =====
## 每轮的 train / val 的 loss、accuracy 在训练循环里记进
## train_loss_list / train_acc_list / val_loss_list / val_acc_list，这里直接拿来画图。
## 不打印每轮记录，只保存曲线图；混淆矩阵写到临时文件并在 VS Code 里打开，避免刷屏。
##

import matplotlib
matplotlib.use("Agg")                 # 只存图不弹窗；想弹窗就看文件末尾的说明
import matplotlib.pyplot as plt

##Windows 上显示中文，不设会全是方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ep = list(epoch_list) if len(epoch_list) == len(train_acc_list) else list(range(len(train_acc_list)))

## ---- 1) loss / accuracy 随 epoch 变化的曲线（只保存图片，不打印每轮记录）----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.plot(ep, train_loss_list, "o-", color="tab:blue", linewidth=1.5,
        markersize=4, label="训练 loss") ##markersize控制原点的直径##
ax.plot(ep, val_loss_list, "s--", color="tab:orange", linewidth=1.5,
        markersize=4, label="验证 loss")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("loss 随 epoch 变化")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(ep, train_acc_list, "o-", color="tab:blue", linewidth=1.5,
        markersize=4, label="训练准确率")
ax.plot(ep, val_acc_list, "s--", color="tab:orange", linewidth=1.5,
        markersize=4, label="验证准确率")
ax.set_xlabel("epoch")
ax.set_ylabel("accuracy")
ax.set_title("accuracy 随 epoch 变化")
ax.set_ylim(0, 1.0)
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

fig.tight_layout() ##自动计算边距，缩放图片大小##
curve_png = os.path.join(OUT_DIR, "learning_curve.png")
fig.savefig(curve_png, dpi=150)
print("\n曲线已保存: %s" % curve_png)

## ---- 2) test 只推理这一次 ----
##【水平翻转 TTA（Test-Time Augmentation）】##
##对同一张图做“原图 + 水平翻转”两次前向，把 softmax 概率平均后再取 argmax。##
##训练时本来就有 50% 概率做水平翻转，模型对翻转是“见过”的，所以两路平均更稳。##
##通过对图片增加机器已知特征，来提高测试正确率##
test_prob = np.zeros((len(x_test), t_test.shape[1]), dtype=np.float32)
for start in range(0, len(x_test), batch_size):
    xb = x_test[start:start + batch_size]                  
    p1 = softmax(network.predict(xb))                      
    xb_flip = np.ascontiguousarray(xb[:, :, :, ::-1])      
    p2 = softmax(network.predict(xb_flip))                 ##镜像图预测概率##
    test_prob[start:start + batch_size] = (p1 + p2) * 0.5  ##两路概率取平均##
y_true = np.argmax(t_test, axis=1)
y_pred = np.argmax(test_prob, axis=1)
test_loss = cross_entropy_error(test_prob, t_test)
test_acc = float(np.mean(y_true == y_pred))
n_correct = int(np.sum(y_true == y_pred))
# TTA 只保留“原图 + 水平翻转”两路前向，softmax 概率平均后取 argmax

print("========== test 结果（全程只推理这一次） ==========")
print("test loss = %.4f    test accuracy = %.4f（%d / %d）"
      % (test_loss, test_acc, n_correct, len(y_true)))
t_last=time.perf_counter()  ##记录现在的时间##
t_total=t_last-t_start
h=int(t_total//3600)
m=int(t_total%3600//60)
s=t_total%60
print("程序运行时间%.1f小时%.1f分钟%.1f秒" %(h,m,s))
##自决定保存权重##
HERE=os.path.dirname(os.path.abspath(__file__))
stamp=time.strftime("%Y%m%d_%H%M")
name="test2_params_acc%.4f_%s.npz" %(test_acc,stamp)
ans=input("\n本次 test accuracy=%.4f,是否保存权重？(y/n)" %test_acc).strip().lower()
if ans =="y":
    from simple_convnet import save_network
    path=os.path.join(HERE,name)
    save_network(network,path)
    print("参数已保存",path)

    ans2=input("是否同时更行网页演示用的 test_params.npz").strip().lower()
    if ans2=="y":
        demo_path=os.path.join(HERE,"test_params.npz")
        save_network(network,demo_path)
        print("参数已保存",demo_path)
else:
    print("参数未保存")


#######以下为混淆矩阵代码#######
n_cls = t_test.shape[1]   ##获得分类数目##
cm = np.zeros((n_cls, n_cls), dtype=np.int64)
np.add.at(cm, (y_true, y_pred), 1)

import tempfile
import subprocess
from matplotlib.colors import ListedColormap, BoundaryNorm

## 文本版（保留原始次数，方便对数字）
cm_txt = os.path.join(tempfile.gettempdir(), "confusion_matrix.txt")
with open(cm_txt, "w", encoding="utf-8") as f:
    f.write("test loss = %.4f    test accuracy = %.4f（%d / %d）\n"
            % (test_loss, test_acc, n_correct, len(y_true)))
    f.write("混淆矩阵 %d×%d，行 = 真实类别，列 = 预测类别\n\n" % (n_cls, n_cls))
    np.savetxt(f, cm, fmt="%d", delimiter=",")

## 颜色：0 次 -> 纯白；1 次 -> 中蓝；次数越多越深，最大次数 -> 深藏蓝
maxc = max(1, int(cm.max()))
_blues = plt.get_cmap("Blues")
colors = [(1.0, 1.0, 1.0, 1.0)]
for k in range(1, maxc + 1):
    colors.append(_blues(0.35 + 0.65 * (k - 1) / max(1, maxc - 1)))
cmap_cm = ListedColormap(colors)
norm_cm = BoundaryNorm(np.arange(-0.5, maxc + 1.5, 1.0), cmap_cm.N)

cm_png = os.path.join(tempfile.gettempdir(), "confusion_matrix.png")
fig_cm, ax_cm = plt.subplots(figsize=(7.2, 6.4))
im = ax_cm.imshow(cm, cmap=cmap_cm, norm=norm_cm, interpolation="nearest")
ax_cm.set_xlabel("预测类别")
ax_cm.set_ylabel("真实类别")
ax_cm.set_title("test 混淆矩阵（%d 类，acc = %.4f）" % (n_cls, test_acc))
ax_cm.set_xticks([])
ax_cm.set_yticks([])
cb = fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04, ticks=range(0, maxc + 1))
cb.set_label("同一个格子的次数")
fig_cm.tight_layout()
fig_cm.savefig(cm_png, dpi=150)          # 存成 RGB 的 PNG

print("混淆矩阵已保存: %s（文本版 %s）" % (cm_png, cm_txt))
try:
    subprocess.Popen('code -r "%s"' % cm_png, shell=True)
except Exception as e:
    print("没能在 VS Code 里自动打开，请手动打开上面的路径：", e)

