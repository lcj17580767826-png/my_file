import numpy as np
import sys,os
sys.path.append(os.pardir)
from dataset.butterfly import load_butterfly
from collections import OrderedDict

from common.util import im2col,col2im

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
#
           
                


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
        N,C,H,W=x.shape
        self.x=x
        out_h=int(1+(H-self.pool_h)/self.stride) ##计算池化后的高##
        out_w=int(1+(W-self.pool_w)/self.stride) ##计算池化后的宽##
        col=im2col(x,self.pool_h,self.pool_w,self.stride,self.pad)
        col=col.reshape(-1,self.pool_h*self.pool_w) ##防止某个通道的最大值被其他通道的最大值覆盖，把通道拆开##  ##？##
        self.argmax=np.argmax(col,axis=1)
        out=np.max(col,axis=1)
        out=out.reshape(N,out_h,out_w,C).transpose(0,3,1,2) ##im2后通道值交替，防止交替，搞错特征值##
        # ##为什么不直接用max函数，且为什么最后一步要transpose##
       
        return out

    def backward(self,dout):
          dout=dout.transpose(0,2,3,1)
          pool_size=self.pool_h*self.pool_w
          dmax=np.zeros((dout.size,pool_size)) ##不增加的话，就只有前向是32，反向为64
          dmax[np.arange(len(self.argmax)),self.argmax.flatten()]=dout.flatten()
          dmax=dmax.reshape(dout.shape+(pool_size,))
          dcol=dmax.reshape(dmax.shape[0]*dmax.shape[1]*dmax.shape[2],-1)
          dx=col2im(dcol,self.x.shape,self.pool_h,self.pool_w,self.stride,self.pad)
          return dx
      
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
        pool2_size=int(conv2_size/2)  
        conv3_size=int(pool2_size-filter_size+2*filter_pad)//filter_stride+1
        pool3_size=int(conv3_size/2)
        pool_output_size=int(filter_num*pool3_size*pool3_size) 
        self.params={}
        ##初始化权重，偏置##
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
        self.params['w5']=np.random.randn(hidden_size,output_size)*np.sqrt(1.0/fan_in_5)
        self.params['b5']=np.zeros(output_size)


        self.layers=OrderedDict()
        ##按顺序计入特殊字典，方便后续可按顺序调用##  ##卷积层、池化层、全连接层、激活层、损失层##
        self.layers['Conv1']=Convolution(self.params['w1'],self.params['b1'],conv_param['stride'],conv_param['pad'])
        self.layers['Relu1']=Relu()
        self.layers['Pool1']=Pooling(pool_h=2,pool_w=2,stride=2)##为什么池化层不需要填充
        self.layers['Conv2']=Convolution(self.params['w2'],self.params['b2'],conv_param['stride'],conv_param['pad'])
        self.layers['Relu2']=Relu()
        self.layers['Pool2']=Pooling(pool_h=2,pool_w=2,stride=2)
        self.layers['Conv3']=Convolution(self.params['w3'],self.params['b3'],conv_param['stride'],conv_param['pad'])
        self.layers['Relu3']=Relu()
        self.layers['Pool3']=Pooling(pool_h=2,pool_w=2,stride=2)
        self.layers['Affine1']=Affine(self.params['w4'],self.params['b4'])  
        self.layers['Relu4']=Relu()
        self.layers['Affine2']=Affine(self.params['w5'],self.params['b5'])
        self.last_layer=Softmaxwithloss()

    def predict(self,x):
        for layer in self.layers.values():
            x=layer.forward(x)

        return x

    def loss(self,x,t):
        y=self.predict(x)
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

        return grads

(x_train,t_train),(x_test,t_test)=load_butterfly(normalize=True,one_hot_label=True,flatten=False,size=64)  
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
iter_nums=300##拿一次高迭代数来预测模型效果，推出后续优化方向## 
# lr=0.01
network=SimpleConvNet()##input_size=784,hidden_size=50,output_size=10 
optimizer=Momentum(lr=0.015,momentum=0.9) 
epoch_list=[]
train_acc_list=[]
val_acc_list=[]

##增强数据##
aug_rng=np.random.RandomState(178)


print("程序已开始")
for i in range(iter_nums):  
           batch_mask=np.random.choice(train_size,batch_size) ##用bool数组来选择训练数据，随机选择batch_size个数据，即每次训练100个数据##
        #    batch_mask=batch_mask.astype(int) 

           x_batch=(x_train[batch_mask])  
           t_batch=(t_train[batch_mask])
           grads=network.gradient(x_batch,t_batch)
           optimizer.update(network.params,grads) ##原地优化，无需赋值##
           if i%iter_per_epoch==0:
               epoch_list.append(i/iter_per_epoch)
               train_acc=network.accuracy(x_train[:1000],t_train[:1000])
               val_acc=network.accuracy(x_val,t_val) 
               train_acc_list.append(train_acc)
               val_acc_list.append(val_acc)
               print(train_acc,val_acc)
print("程序已结束")


### ===== 训练结束后：全量验收 + 画学习曲线 =====
import matplotlib
# matplotlib.use("Agg")  ##有有就不会弹窗，没有就不会弹窗##               
import matplotlib.pyplot as plt



##Windows 上显示中文，不设会全是方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

print("\n最终评估（分批，不会爆内存）……")
final_train = network.accuracy(x_train,t_train) 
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
plt.ylim(0,1.02)##原本为1.02  ylim
plt.xlim(0,max(epoch_list)) ##把x的边界改为0到max——epoch##
plt.tight_layout()

plt.savefig(r"A:\python\learning_curve.png",dpi=150)
print("曲线已保存: A:\\python\\learning_curve.png")
import numpy as np
import sys,os
sys.path.append(os.pardir)
from dataset.butterfly import load_butterfly
from collections import OrderedDict

from common.util import im2col,col2im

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
        N,C,H,W=x.shape
        self.x=x
        out_h=int(1+(H-self.pool_h)/self.stride) ##计算池化后的高##
        out_w=int(1+(W-self.pool_w)/self.stride) ##计算池化后的宽##
        col=im2col(x,self.pool_h,self.pool_w,self.stride,self.pad)
        col=col.reshape(-1,self.pool_h*self.pool_w) ##防止某个通道的最大值被其他通道的最大值覆盖，把通道拆开##  ##？##
        self.argmax=np.argmax(col,axis=1)
        out=np.max(col,axis=1)
        out=out.reshape(N,out_h,out_w,C).transpose(0,3,1,2) ##im2后通道值交替，防止交替，搞错特征值##
        # ##为什么不直接用max函数，且为什么最后一步要transpose##
       
        return out

    def backward(self,dout):
          dout=dout.transpose(0,2,3,1)
          pool_size=self.pool_h*self.pool_w
          dmax=np.zeros((dout.size,pool_size)) ##不增加的话，就只有前向是32，反向为64
          dmax[np.arange(len(self.argmax)),self.argmax.flatten()]=dout.flatten()
          dmax=dmax.reshape(dout.shape+(pool_size,))
          dcol=dmax.reshape(dmax.shape[0]*dmax.shape[1]*dmax.shape[2],-1)
          dx=col2im(dcol,self.x.shape,self.pool_h,self.pool_w,self.stride,self.pad)
          return dx
      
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
        pool2_size=int(conv2_size/2)  
        conv3_size=int(pool2_size-filter_size+2*filter_pad)//filter_stride+1
        pool3_size=int(conv3_size/2)
        pool_output_size=int(filter_num*pool3_size*pool3_size) 
        self.params={}
        ##初始化权重，偏置##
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
        self.params['w5']=np.random.randn(hidden_size,output_size)*np.sqrt(1.0/fan_in_5)
        self.params['b5']=np.zeros(output_size)


        self.layers=OrderedDict()
        ##按顺序计入特殊字典，方便后续可按顺序调用##  ##卷积层、池化层、全连接层、激活层、损失层##
        self.layers['Conv1']=Convolution(self.params['w1'],self.params['b1'],conv_param['stride'],conv_param['pad'])
        self.layers['Relu1']=Relu()
        self.layers['Pool1']=Pooling(pool_h=2,pool_w=2,stride=2)##为什么池化层不需要填充
        self.layers['Conv2']=Convolution(self.params['w2'],self.params['b2'],conv_param['stride'],conv_param['pad'])
        self.layers['Relu2']=Relu()
        self.layers['Pool2']=Pooling(pool_h=2,pool_w=2,stride=2)
        self.layers['Conv3']=Convolution(self.params['w3'],self.params['b3'],conv_param['stride'],conv_param['pad'])
        self.layers['Relu3']=Relu()
        self.layers['Pool3']=Pooling(pool_h=2,pool_w=2,stride=2)
        self.layers['Affine1']=Affine(self.params['w4'],self.params['b4'])  
        self.layers['Relu4']=Relu()
        self.layers['Affine2']=Affine(self.params['w5'],self.params['b5'])
        self.last_layer=Softmaxwithloss()

    def predict(self,x):
        for layer in self.layers.values():
            x=layer.forward(x)

        return x

    def loss(self,x,t):
        y=self.predict(x)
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

        return grads

(x_train,t_train),(x_test,t_test)=load_butterfly(normalize=True,one_hot_label=True,flatten=False,size=64)  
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
iter_nums=300##拿一次高迭代数来预测模型效果，推出后续优化方向## 
# lr=0.01
network=SimpleConvNet()##input_size=784,hidden_size=50,output_size=10 
optimizer=Momentum(lr=0.015,momentum=0.9) 
epoch_list=[]
train_acc_list=[]
val_acc_list=[]

##增强数据##
aug_rng=np.random.RandomState(178)


print("程序已开始")
for i in range(iter_nums):  
           batch_mask=np.random.choice(train_size,batch_size) ##用bool数组来选择训练数据，随机选择batch_size个数据，即每次训练100个数据##
        #    batch_mask=batch_mask.astype(int) 

           x_batch=(x_train[batch_mask])  
           t_batch=(t_train[batch_mask])
           grads=network.gradient(x_batch,t_batch)
           optimizer.update(network.params,grads) ##原地优化，无需赋值##
           if i%iter_per_epoch==0:
               epoch_list.append(i/iter_per_epoch)
               train_acc=network.accuracy(x_train[:1000],t_train[:1000])
               val_acc=network.accuracy(x_val,t_val) 
               train_acc_list.append(train_acc)
               val_acc_list.append(val_acc)
               print(train_acc,val_acc)
print("程序已结束")


### ===== 训练结束后：全量验收 + 画学习曲线 =====
import matplotlib
# matplotlib.use("Agg")  ##有有就不会弹窗，没有就不会弹窗##               
import matplotlib.pyplot as plt



##Windows 上显示中文，不设会全是方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

print("\n最终评估（分批，不会爆内存）……")
final_train = network.accuracy(x_train,t_train) 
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
plt.ylim(0,1.02)##原本为1.02  ylim
plt.xlim(0,max(epoch_list)) ##把x的边界改为0到max——epoch##
plt.tight_layout()

plt.savefig(r"A:\python\learning_curve.png",dpi=150)
print("曲线已保存: A:\\python\\learning_curve.png")
