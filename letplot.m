function letplot(p,r,c) 
% Відображення вектора символу у вигляді матриці r на c 
x=[-.1 -.1  .1 .1 ]*5; 
y=[ .1 -.1 -.1 .1 ]*5; 
xx=zeros(r,c); 
for i=1:r 
 j=c*i-c+1; 
 xx(i,:)=p(j:j+c-1,1)'; 
end; 
p = xx; 
[r,c]=size(p); 
hold on 
axis('manual','off','ij') 
axis([2 c-1 0 r+1]) 
axis('equal'); 
for j=1:c 
  for i=1:r 
   if p(i,j)==1 
        u=x+j; v=y+i; 
        fill(u,v,'g') 
   else 
        plot(j,i,'go','markersize',2) 
   end 
  end 
end 
hold off 
