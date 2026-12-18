import numpy as np
import sys,os
sys.path.append(os.pardir)
from dataset.butterfly import load_butterfly
from collections import OrderedDict
from PIL import Image

from my_im2col import im2col,col2im
import time

def affine(w,b,x):
     ##负责算输出的矩阵神经##
    a=np.dot(x,w)+b
    return a

def relu(x):
    ##激活函数，小于等于0的自动抛弃
    return np.maximum(0,x)

# def sigmoid(x):
#     ##另一种激活函数，可用于缩小范围，但仍保留大小关系##
#     # x_max=np.max(x)
#     # x=x-x_max
#     return 1/(1+np.exp(-x))

def softmax(x):
    ##输出函数，将输出值压缩到0-1之间，并且保证输出和为1，用于分类问题##
    if x.ndim==2:
        x=x-np.max(x,axis=1,keepdims=True)
        # print(np.exp(x)/np.sum(np.exp(x),axis=1,keepdims=True))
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
     C,H,W=img.shape  ##为什么要保证种子的统一## ##保证种子的统一，保证每次随机出来的都是合法的##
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
#    x=x.copy() ##花式索引，无需copy##
    N,C,H,W=x.shape

    for k in range(N):
        ##每一个数据都要做处理##
        if rng.rand()<0.8:
            ##随机裁剪缩放##
            x[k]=random_resized_crop(x[k],rng)

        if rng.rand() <0.5:

            #水平翻转##
            x[k]=x[k][:,:,::-1]
        if rng.rand() <0.5:
            ##移动##
            ##::-1放在高为上下，宽就为左右##
            ##-1时为倒叙切片，1时为正序切片，即把相应位置的元素倒过来##
            pad=8##为什么pad取八## ##最大可平移像素为边长的四分之一--不唯一，但一般这么取最好##
            xp=np.pad(x[k],((0,0),(pad,pad),(pad,pad)),mode="reflect")
            dy=rng.randint(0,2*pad+1)
            dx=rng.randint(0,2*pad+1)
            ##randint生成随机数，第一个参数为最小值，第二个参数为最大值,左闭右开##
            x[k]=xp[:,dy:dy+H,dx:dx+W]

        if rng.rand() <0.5: ##亮度抖动##
                x[k]=x[k]*rng.uniform(0.85,1.15)

        if rng.rand() <0.3: ##随机擦除##
            ##已经有了随机裁剪缩放，所以随机擦除的值无需过大##
    #             ch=rng.randint(H//8,H//4+1)
    #             cw=rng.randint(W//8,W//4+1)
    #             cy=rng.randint(0,H-ch+1)
    #             cx=rng.randint(0,W-cw+1)
    #             x[k,:,cy:cy+ch,cx:cx+cw]=0.0
    # return np.clip(x,0.0,1.0) ##return在循环内部，一次改变就中止##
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
    # """分批统计 loss 和 accuracy（BN 走滑动统计量，等价于推理模式）"""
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
        #  out=sigmoid(x)

        return out

    def backward(self,dout):
        ##反向传播##
        dx=np.dot(dout,self.w.T) 
        self.dw=np.dot(self.x.T,dout)
        self.db=np.sum(dout,axis=0) ##求和，因为每个神经元都被偏置影响，所以需要把他们的倒数求和##
        dx=dx.reshape(self.x_shape)

        return dx

class Relu:
    def __init__(self):
        self.mask=None

    def forward(self,x):
        self.mask=(x<=0)
        out=x.copy()
        out[self.mask]=0

        return out

    def backward(self,dout):
        dout[self.mask]=0 ##前向传播时小于0的反向传播时为0##
        dx=dout

        return dx

# class Sigmoid:
#     ##基本不使用，在数值较大时对于数字的敏感度会降低，所以用relu代替##
#     def __init__(self):
#         self.x=None
#         self.out=None

#     def forward(self,x):
#         self.x=x
#         self.out=sigmoid(x)

#         return self.out

#     def backward(self,dout):
#         dx=dout*(1-self.out)*(self.out) ##方向传播时为dout*（1-y）*y##

#         return dx

class Softmaxwithloss:
    ##输出并计算损失值##
    def __init__(self):
        self.loss=None
        self.y=None
        self.t=None

    def forward(self,x,t):
        self.t=t
        self.y=softmax(x)
        self.loss=cross_entropy_error(self.y,t)

        return self.loss

    def backward(self,dout=1):
        batch_size=self.t.shape[0]
        dx=(self.y-self.t)/batch_size

        return dx




class Convolution:
    ##卷积类，包含前向与反向传播##
    def __init__(self,w,b,stride=1,pad=0):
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

        col=im2col(x,FH,FW,self.stride,self.pad) ##将输入数据从四维展开成二维，方便计算##
        self.x=x
        self.col=col
        col_w=self.w.reshape(FN,-1).T  ##将权重从四维展开成二维，便于计算##
        self.col_w=col_w
        out=affine(col_w,self.b,col)

        out=out.reshape(N,out_h,out_w,-1).transpose(0,3,1,2)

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
    def __init__(self,pool_h,pool_w,stride=1,pad=0):
        self.pool_h=pool_h
        self.pool_w=pool_w
        self.stride=stride
        self.pad=pad
        self.argmax=None
        self.x=None

    def forward(self,x):
        self.x=x
        N,C,H,W=x.shape
       
        out_h=int(1+(H-self.pool_h)/self.stride) ##计算池化后的高##
        out_w=int(1+(W-self.pool_w)/self.stride) ##计算池化后的宽##
        col=im2col(x,self.pool_h,self.pool_w,self.stride,self.pad)
        col=col.reshape(-1,self.pool_h*self.pool_w) ##防止某个通道的最大值被其他通道的最大值覆盖，把通道拆开##  ##？##
        self.argmax=np.argmax(col,axis=1)
        out=np.max(col,axis=1)
        out=out.reshape(N,out_h,out_w,C).transpose(0,3,1,2) ##im2后通道值交替，防止交替，搞错特征值##
        # ##为什么不直接用max函数，且为什么最后一步要transpose##
        # self.out_h,self.out_w=out_h,out_w ##取能放下完整窗口的区域##
        # x2=x[:,:,:out_h*self.pool_h,:out_w*self.pool_w]
        # xr=x2.reshape(N,C,out_h,self.pool_h,out_w,self.pool_w)
        # xt=xr.transpose(0,1,2,4,3,5).reshape(N,C,out_h,out_w,self.pool_h*self.pool_w)
        # ##不使用im2col，使得内存搬运更小，加快速度## ##仅限于非重叠池化使用，pool=stride##
        # self.argmax=xt.argmax(axis=-1)

        # return xt.max(axis=-1)
        return out

    def backward(self,dout):
          dout=dout.transpose(0,2,3,1)
          pool_size=self.pool_h*self.pool_w
          dmax=np.zeros((dout.size,pool_size),dtype=dout.dtype) ##不增加的话，就只有前向是32，反向为64
          dmax[np.arange(len(self.argmax)),self.argmax.flatten()]=dout.flatten()
          dmax=dmax.reshape(dout.shape+(pool_size,))
          dcol=dmax.reshape(dmax.shape[0]*dmax.shape[1]*dmax.shape[2],-1)
          dx=col2im(dcol,self.x.shape,self.pool_h,self.pool_w,self.stride,self.pad)
          return dx
          ##前向 argmax 记路，反向照着路把梯度放回去
          # 。 最大值位置拿上游梯度，其他位置一律 0；重叠的像素用 col2im 累加。
          ##仅限于stride=pool时使用##
        #   N,C,H,W=self.x_shape
        #   ps=self.pool_h*self.pool_w
        #   dmax=np.zeros((N,C,self.out_h,self.out_w,ps),dtype=dout.dtyoe)
        #   np.put_along_axis(dmax,self.argmax[...,None],dout[...,None],axis=-1)
        #   dx=np.zeros((N,C,H,W),dtype=dout.dtype)
        #   dx[:,:,:self.out_h*self.pool_h,:self.out_w*self.pool_w]
        #   dmax.reshape(N,C,self.out_h,self.out_w,self.pool_h,self.pool_w).transpose(0,1,2,4,3,5).reshape
        #   (N,C,self.out_h*self.pool_h,self.out_w*self.pool_w)

        #   return dx


#           首先来看一下SimpleConvNet的初始化（__init__），取下面这些参数。参数
# • input_dim―输入数据的维度：（通道，高，长）
# • conv_param―卷积层的超参数（字典）。字典的关键字如下：
# filter_num―滤波器的数量
# filter_size―滤波器的大小
# stride―步幅
# pad―填充
# • hidden_size―隐藏层（全连接）的神经元数量
# • output_size―输出层（全连接）的神经元数量
# • weitght_int_std―初始化时权重的标准差
class BatchNorm:
    ##批归一化，防止梯度消失##
    def __init__(self,gamma,beta,momentum=0.9,eps=1e-5):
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
            m=x.mean(axis=(0,2,3))
            v=x.var(axis=(0,2,3))
            self.inv_std=1.0/np.sqrt(v+self.eps)
            self.xhat=(x-m.reshape(1,C,1,1))*self.inv_std.reshape(1,C,1,1)
            self.running_mean=self.momentum*self.running_mean+(1-self.momentum)*m
            self.running_var=self.momentum*self.running_var+(1-self.momentum)*v*N/(N-1)
        else:  
            self.xhat=(x-self.running_mean.reshape(1,C,1,1))/np.sqrt(self.running_var.reshape(1,C,1,1)+self.eps)

        return self.gamma.reshape(1,C,1,1)*self.xhat+self.beta.reshape(1,C,1,1)

    def backward(self,dout):
        N=dout.shape[0]*dout.shape[2]*dout.shape[3]
        self.dgamma=(dout*self.xhat).sum(axis=(0,2,3))
        self.dbeta=dout.sum(axis=(0,2,3))
        dxhat=dout*self.gamma.reshape(1,-1,1,1)
        dx=(self.inv_std.reshape(1,-1,1,1)/N)*(N*dxhat-dxhat.sum(axis=(0,2,3)).reshape(1,-1,1,1)
        -self.xhat*(dxhat*self.xhat).sum(axis=(0,2,3)).reshape(1,-1,1,1))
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
    def __init__(self,lr=0.01,momentum=0.9):
        self.lr=lr
        self.momentum=momentum
        self.v=None

    def update(self,params,grads):
        if self.v is None:
            self.v={}
            for key,val in params.items(): ##把权重w看成v##
                self.v[key]=np.zeros_like(val)

        for key in params.keys(): ##更新权重##
            self.v[key]=self.momentum*self.v[key]-self.lr*grads[key]
            params[key]+=self.v[key]

            ##原地优化，无需return##

        
class  SimpleConvNet:
     ####层数增加要点，记得先画形状链####
                                                     ##卷积核的数目##
                                                     ##从16改为32尝试##
    def __init__(self,input_dim=(3,64,64),conv_param={'filter_num':24,'filter_size':3,'pad':1,'stride':1},  # ←【改1】input_dim 改成 (3,64,64)。32 输入时三层卷积会算到 Pool3=0 直接崩；64 才行：64→60→30→26→13→9→4
                 hidden_size=100,output_size=100,weight_init_std=0.01):
        filter_num=conv_param['filter_num']
        filter_size=conv_param['filter_size']
        filter_pad=conv_param['pad']
        filter_stride=conv_param['stride']
        input_size=input_dim[1]
        conv1_size=int(input_size-filter_size+2*filter_pad)//filter_stride+1
        pool1_size=int(conv1_size/2)
        conv2_size=int(pool1_size-filter_size+2*filter_pad)//filter_stride+1          
        pool2_size=int(conv2_size/2)  # ←【改2】这里再加两行：conv3_size=int(pool2_size-filter_size+2*filter_pad)//filter_stride+1 ; pool3_size=int(conv3_size/2)
        conv3_size=int(pool2_size-filter_size+2*filter_pad)//filter_stride+1
        pool3_size=int(conv3_size/2)
        pool_output_size=int(filter_num*pool3_size*pool3_size)  # ←【改2续】pool_output_size 改成 int(filter_num*pool3_size*pool3_size)。64 输入 + 16 核 → 16*4*4=256
        self.params={}
        ##初始化权重，偏置##
        fan_in=input_dim[0]*filter_size*filter_size
        self.params['w1']=np.random.randn(filter_num,input_dim[0],
                                        filter_size,filter_size)*np.sqrt(2.0/fan_in)
        self.params['b1']=np.zeros(filter_num)
        fan_in_1=filter_num*filter_size*filter_size
        self.params['w2']=np.random.randn(filter_num,filter_num,  # ←【改3】w2 这行本身对（16←16）；下面要再加一组给第三层卷积：w3=randn(filter_num,filter_num,k,k)、b3=zeros(filter_num)
                                        filter_size,filter_size)*np.sqrt(2.0/fan_in_1) ##卷积权重初始化##
        self.params['b2']=np.zeros(filter_num)
        self.params['w3']=np.random.randn(filter_num,filter_num,filter_size,filter_size)*np.sqrt(2.0/fan_in_1).astype(np.float32)
        self.params['b3']=np.zeros(filter_num)
        fan_in_4=pool_output_size
        self.params['w4']=np.random.randn(pool_output_size,hidden_size)*np.sqrt(2.0/fan_in_4)  # ←【改4】w4=randn(pool_output_size,hidden_size)、b4=zeros(hidden_size)加了第三层后全连接要顺延：w4=(256,100)、b4=(100)、w5=(100,100)、b5=(100)。注意别和卷积的 w3/b3 撞名
        self.params['b4']=np.zeros(hidden_size)
        fan_in_5=hidden_size
        self.params['w5']=np.random.randn(hidden_size,output_size)*np.sqrt(1.0/fan_in_5)
        self.params['b5']=np.zeros(output_size)
        self.params['g1']=np.ones(filter_num,dtype=np.float32)
        self.params['bet1']=np.zeros(filter_num,dtype=np.float32)
        self.params['g2']=np.ones(filter_num,dtype=np.float32)
        self.params['bet2']=np.zeros(filter_num,dtype=np.float32)
        self.params['g3']=np.ones(filter_num,dtype=np.float32)
        self.params['bet3']=np.zeros(filter_num,dtype=np.float32)
        ##统一成 float32：必须在建 layers 之前做，否则层里存的还是旧数组##
        for k_1 in self.params:
            self.params[k_1]=self.params[k_1].astype(np.float32)

        self.layers=OrderedDict()
        ##按顺序计入特殊字典，方便后续可按顺序调用##  ##卷积层、池化层、全连接层、激活层、损失层##
        self.layers['Conv1']=Convolution(self.params['w1'],self.params['b1'],conv_param['stride'],conv_param['pad'])
        self.layers['BN1']=BatchNorm(self.params['g1'],self.params['bet1'])
        self.layers['Relu1']=Relu()
        self.layers['Pool1']=Pooling(pool_h=2,pool_w=2,stride=2)##为什么池化层不需要填充
        ##卷积层不使用dropout，全连接层使用##
        # self.layers['Dropout1']=Dropout(0.2)
        self.layers['Conv2']=Convolution(self.params['w2'],self.params['b2'],conv_param['stride'],conv_param['pad'])
        self.layers['BN2']=BatchNorm(self.params['g2'],self.params['bet2'])
        self.layers['Relu2']=Relu()
        self.layers['Pool2']=Pooling(pool_h=2,pool_w=2,stride=2)
        # self.layers['Dropout2']=Dropout(0.2)
        self.layers['Conv3']=Convolution(self.params['w3'],self.params['b3'],conv_param['stride'],conv_param['pad'])
        self.layers['BN3']=BatchNorm(self.params['g3'],self.params['bet3'])
        self.layers['Relu3']=Relu()
        self.layers['Pool3']=Pooling(pool_h=2,pool_w=2,stride=2)
        # self.layers['Dropout3']=Dropout(0.2)
        self.layers['Affine1']=Affine(self.params['w4'],self.params['b4'])  # ←【改5】层链改成：Pool2→Conv3→Relu3→Pool3→Affine1(w4,b4)→Relu→Affine2(w5,b5)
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
        # y=self.predict(x)
        # y=np.argmax(y,axis=1)
        if t.ndim!=1:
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
        layers.reverse()##反转，按反向顺嘘调用##
        for layer in layers:
            dout=layer.backward(dout)

        grads={}  # ←【改6】grads 要同步：conv3 用 w3/b3；Affine1 变 w4/b4；Affine2 变 w5/b5（键名必须和 params 一一对应）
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

        return grads

(x_train,t_train),(x_test,t_test)=load_butterfly(normalize=True,one_hot_label=True,flatten=False,size=64)  # ←【改7】加 size=64；并在下面按固定种子切 10% 做验证集：perm=np.random.RandomState(42).permutation(len(x))
rng=np.random.RandomState(42) ##打乱训练数据##
perm=rng.permutation(len(x_train))
x_train,t_train=x_train[perm],t_train[perm]
validation_rate=0.2  ##分割训练数组，分为训练集和验证集##
validation_num=int(x_train.shape[0]*validation_rate)
x_val=x_train[:validation_num]
t_val=t_train[:validation_num]
x_train=x_train[validation_num:]
t_train=t_train[validation_num:]
train_size=x_train.shape[0]
batch_size=100
iter_per_epoch=max(int(train_size/batch_size),1)
iter_nums=3000##拿一次高迭代数来预测模型效果，推出后续优化方向##  # ←【提示】加了增强后数据变难，迭代数要 ×1.5~2（比如 4500~6000）
# lr=0.01
network=SimpleConvNet()##input_size=784,hidden_size=50,output_size=10  # ←【改8】SimpleConvNet 的默认值改成 input_dim=(3,64,64) 后，这行不用动
optimizer=Momentum(lr=0.04,momentum=0.9)  # ←【改13★必改】这里还是 0.1！实测 lr=0.1 会让 loss 炸到 9.7、准确率卡 1.5%；改成 lr=0.015（实测最优）
train_acc_list=[]
val_acc_list=[]
train_loss_list=[]
val_loss_list=[]
epoch_list=[]
##增强数据##
aug_rng=np.random.RandomState(178)
# network=SimpleConvNet()
# print(network.params['w1'].dtype)                # float32
# print(network.predict(x_train[:8]).dtype)        # float32
# print(network.gradient(x_train[:8],t_train[:8])['w1'].dtype)  # float32
# validation_rate=0.2
# validation_num=int(x_train.shape[0]*validation_rate)
# x_val=x_train[:validation_num]
# t_val=t_train[:validation_num]
# x_train=x_train[validation_num:]
# t_train=t_train[validation_num:]


# def eval_split(x, t):
#     # """分批统计 loss 和 accuracy（BN 走滑动统计量，等价于推理模式）"""
#     loss_sum, correct, n = 0.0, 0, 0
#     for start in range(0, len(x), batch_size):
#         xb, tb = x[start:start + batch_size], t[start:start + batch_size]
#         logits = network.predict(xb)                 # 默认 training=False
#         loss_sum += cross_entropy_error(softmax(logits), tb) * len(xb)
#         correct += int(np.sum(np.argmax(logits, axis=1) == np.argmax(tb, axis=1)))
#         n += len(xb)
#     return loss_sum / n, correct / n


print("正在运行:", __file__)
print("程序已开始")
for i in range(iter_nums):  
           batch_mask=np.random.choice(train_size,batch_size) ##用bool数组来选择训练数据，随机选择batch_size个数据，即每次训练100个数据##
        #    batch_mask=batch_mask.astype(int) 

           x_batch=(x_train[batch_mask])  # ←【改12】数据增强在这里：x_batch=augment_batch(x_train[batch_mask],aug_rng)；验证集/测试集千万不要增强
           augment_batch(x_batch,aug_rng) ##原地修改
           t_batch=(t_train[batch_mask])
           grads=network.gradient(x_batch,t_batch)
        #    for key in ('w1','b1','w2','b2','w3','b3'):
        #        network.params[key]-=lr*grads[key]
           for k in('w1','w2','w3','w4','w5'):
               grads[k]=grads[k]+5e-4*network.params[k]
           optimizer.update(network.params,grads) ##原地优化，无需赋值##
           if i%iter_per_epoch==0:
               epoch_list.append(i/iter_per_epoch)
               train_loss,train_acc=eval_split(x_train[:1000],t_train[:1000])  ##一次前向同时拿到 loss 和 acc##
               val_loss,val_acc=eval_split(x_val,t_val)  # ←【改9★合规】每轮只评估 val，不碰 test（赛题第 4 条：test 只能推理一次）
               train_acc_list.append(train_acc)
               val_acc_list.append(val_acc)
               train_loss_list.append(train_loss)
               val_loss_list.append(val_loss)
               print(train_acc,val_acc)
print("程序已结束")

# # ===== 保存训练好的参数（新增）：网页演示 web_demo_test2.py 会读这个文件 =====
# from simple_convnet import save_network
# CKPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test2_params.npz")
# save_network(network, CKPT_PATH)
# print("参数已保存:", CKPT_PATH)



### ===== 训练结束后：保存曲线 + test 准确率和混淆矩阵（赛题基础要求 5） =====
## 每轮的 train / val 的 loss、accuracy 在训练循环里记进
## train_loss_list / train_acc_list / val_loss_list / val_acc_list，这里直接拿来画图。
## 不打印每轮记录，只保存曲线图；混淆矩阵写到临时文件并在 VS Code 里打开，避免刷屏。
##
## 注：第 5 条写的是「用测试集计算本轮测试集」，但第 4 条要求 test 只能推理一次，
##     两条冲突，所以每轮评估用验证集，真正的 test 只在最后推理这一次。
import matplotlib
# matplotlib.use("Agg")                 # 只存图不弹窗；想弹窗就看文件末尾的说明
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
        markersize=4, label="训练 loss")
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

fig.tight_layout()
curve_png = os.path.join(OUT_DIR, "learning_curve.png")
fig.savefig(curve_png, dpi=150)
print("\n曲线已保存: %s" % curve_png)

## ---- 2) test 只推理这一次 ----
test_prob = np.zeros((len(x_test), t_test.shape[1]), dtype=np.float32)
for start in range(0, len(x_test), batch_size):
    test_prob[start:start + batch_size] = softmax(network.predict(x_test[start:start + batch_size]))
y_true = np.argmax(t_test, axis=1)
y_pred = np.argmax(test_prob, axis=1)
test_loss = cross_entropy_error(test_prob, t_test)
test_acc = float(np.mean(y_true == y_pred))
n_correct = int(np.sum(y_true == y_pred))

print("========== test 结果（全程只推理这一次） ==========")
print("test loss = %.4f    test accuracy = %.4f（%d / %d）"
      % (test_loss, test_acc, n_correct, len(y_true)))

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

    ans2=input("是否同时更行网页演示用的 test2_params.npz").strip().lower()
    if ans2=="y":
        demo_path=os.path.join(HERE,"test_params.npz")
        save_network(network,demo_path)
        print("参数已保存",demo_path)
else:
    print("参数未保存")

## ---- 3) 混淆矩阵：0 次 = 白，1 次及以上 = 由中蓝到深蓝，临时文件 + 在 VS Code 里打开 ----
n_cls = t_test.shape[1]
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
