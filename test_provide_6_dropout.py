import numpy as np
import sys,os
sys.path.append(os.pardir)
from dataset.butterfly import load_butterfly
from collections import OrderedDict

from my_im2col import im2col,col2im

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

def augment_batch(x,rng):
#    x=x.copy() ##花式索引，无需copy##
    N,C,H,W=x.shape

    for k in range(N):
        ##每一个数据都要做处理##
        if rng.rand() <0.5:
            x[k]=x[k][:,:,::-1]
        if rng.rand() <0.5:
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
        self.running_mean=None
        self.running_var=None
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
            self.running_var=self.momentum*self.running_var+(1-self.momentum)*v*N(N-1)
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
    def __init__(self,input_dim=(3,64,64),conv_param={'filter_num':16,'filter_size':3,'pad':1,'stride':1},  # ←【改1】input_dim 改成 (3,64,64)。32 输入时三层卷积会算到 Pool3=0 直接崩；64 才行：64→60→30→26→13→9→4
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
        self.layers['Conv2']=Convolution(self.params['w2'],self.params['b2'],conv_param['stride'],conv_param['pad'])
        self.layers['BN2']=BatchNorm(self.params['g2'],self.params['bet2'])
        self.layers['Relu2']=Relu()
        self.layers['Pool2']=Pooling(pool_h=2,pool_w=2,stride=2)
        self.layers['Conv3']=Convolution(self.params['w3'],self.params['b3'],conv_param['stride'],conv_param['pad'])
        self.layers['BN3']=BatchNorm(self.params['g3'],self.params['bet3'])
        self.layers['Relu3']=Relu()
        self.layers['Pool3']=Pooling(pool_h=2,pool_w=2,stride=2)
        self.layers['Affine1']=Affine(self.params['w4'],self.params['b4'])  # ←【改5】层链改成：Pool2→Conv3→Relu3→Pool3→Affine1(w4,b4)→Relu→Affine2(w5,b5)
        self.layers['Relu4']=Relu()
        self.layers['Dropout1']=Dropout(0.3)
        self.layers['Affine2']=Affine(self.params['w5'],self.params['b5'])
        self.last_layer=Softmaxwithloss()

    def predict(self,x,training=False):
        for layer in self.layers.values():
            if hasattr(layer,'training'):
                 layer.training=training
            x=layer.forward(x)

        return x

    def loss(self,x,t):
        y=self.predict(x,trainint=True)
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
        grads['g1']=self.layers['BN1'].dg
        grads['bet1']=self.layers['BN1'].dbet
        grads['g2']=self.layers['BN2'].dg
        grads['bet2']=self.layers['BN2'].dbet
        grads['g3']=self.layers['BN3'].dg
        grads['bet3']=self.layers['BN3'].dbet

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
optimizer=Momentum(lr=0.015,momentum=0.9)  # ←【改13★必改】这里还是 0.1！实测 lr=0.1 会让 loss 炸到 9.7、准确率卡 1.5%；改成 lr=0.015（实测最优）
train_acc_list=[]
val_acc_list=[]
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
           optimizer.update(network.params,grads) ##原地优化，无需赋值##
           if i%iter_per_epoch==0:
               epoch_list.append(i/iter_per_epoch)
               train_acc=network.accuracy(x_train[:1000],t_train[:1000])
               val_acc=network.accuracy(x_val,t_val)  # ←【改9★合规】test_acc 改成 val_acc=network.accuracy(x_val,t_val)。赛题第 4 条：test 只能推理一次，不能每轮评估
               train_acc_list.append(train_acc)
               val_acc_list.append(val_acc)
               print(train_acc,val_acc)
print("程序已结束")
# xb = x_train[:100]
# print("原始 :", xb.shape, xb.min(), xb.max())

# aug = augment_batch(xb, np.random.RandomState(0))
# print("增强 :", aug.shape, aug.min(), aug.max())

# print("原数据被改动了吗:", np.abs(xb - x_train[:100]).max())   # 应为 0.0


### ===== 训练结束后：全量验收 + 画学习曲线 =====
import matplotlib
# matplotlib.use("Agg")                 # 只存图不弹窗；想弹窗就看文件末尾的说明
import matplotlib.pyplot as plt

# fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
# ax[0].imshow(xb[0].transpose(1, 2, 0)); ax[0].set_title("原图")
# ax[1].imshow(aug[0].transpose(1, 2, 0)); ax[1].set_title("增强后")
# plt.tight_layout(); plt.show()

##Windows 上显示中文，不设会全是方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

print("\n最终评估（分批，不会爆内存）……")
final_train = network.accuracy(x_train,t_train)  # ←【改10】最终评估分三行：train / val / test 各一次；test 全程只在这里出现
final_test = network.accuracy(x_val,t_val)
print("训练集（前 %d 张）: %.4f" % (len(x_train), final_train))
print("测试集（全部 %d 张）: %.4f" % (len(x_val), final_test))

# 两条曲线画在一张图上
plt.figure(figsize=(7,4.5))
plt.plot(range(len(train_acc_list)),train_acc_list,"o-",  # ←【改11】曲线第一条保持 train，第二条改成验证集（label 改成「验证准确率」）
         color="tab:blue",linewidth=1.5,markersize=5,label="训练准确率")
plt.plot(range(len(val_acc_list)),val_acc_list,"s--",
         color="tab:orange",linewidth=1.5,markersize=5,label="验证准确率")
plt.xlabel("评估次数")
plt.ylabel("准确率")
plt.title("SimpleConvNet 在蝴蝶图像上的学习曲线")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.ylim(0,0.5)##原本为1.02  ylim
plt.xlim(0,max(epoch_list)) ##把x的边界改为0到max——epoch##
plt.tight_layout()

plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "learning_curve.png"), dpi=150)
print("曲线已保存:", os.path.join(os.path.dirname(os.path.abspath(__file__)), "learning_curve.png"))
