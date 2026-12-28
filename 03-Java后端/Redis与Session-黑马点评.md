# Redis 基础知识(黑马点评)

### 1 Session登陆原流程

流程图![image-20261023191635484](../配图/redis-session.png)

#### tomcat原理

用户通过tcp简历和tomcat的链接。套接字实现请求接受和发送 

tomcat 实现端口和套接字  此外实现监听线程和工作池线程管理 

WebApp 管理三层架构。

![image-20261023191933561](../配图/tomcat-thread.png)

用户对应着找tomcat线程池中某一个线程 工作。使用完后回收。我们通过threadlocal 实现线程隔离 1