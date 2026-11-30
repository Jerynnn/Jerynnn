function x = noisy(x,n) 
% Інвертування випадкових пікселів у вхідних образах 
if nargin < 2 n=1; end; 
[r,c]=size(x); 
if n<1 | n>(r*c)   
 error(' Wrong number of elements to be inverted'); 
end 
for q=1:c 
 for k=1:n 
  i(1) = fix(rand(1)*r+1); 
  for k=2:r 
    i(k) = fix(rand(1)*r+1); 
    repeated =1; 
    while repeated 
      repeated=0;  
      i(k) = fix(rand(1)*r+1);     
      for m=k-1:-1:1 
       if  i(k)==i(m)  
       repeated =1; 
       end 
      end 
    end 
  end 
  x(i(k),q) = ~x(i(k),q); 
 end 
end 
