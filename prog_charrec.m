clear all; 
tic; 
echo off 
Out_Input=0; 
% Введення параметрів варіанту через діалогове вікно 
while Out_Input==0; 
   answer = inputdlg({'File name of input data', 'Sum-squared error goal:', ... 
       'Max. number of epoch to train Neural Network:', 'Struct. of Neural Network', ... 
       'Size of Characters[rows columns]','Range of noise','Tests number'}, ... 
       'Lab #7 Obraz Recognition:',1,{'rus8_input.csv','0.1','5000','35 5 10','7 5','1:10','5'}); 
   if isempty(answer) 
      button = questdlg('Do you want to continue?','Continue Operation','Yes','No','Help','No'); 
      if strcmp(button,'No') 
         Quit; 
      end    
   else 
      Out_Input=1; 
   end 
end 
 
Input_File = answer{1}; 
train_accuracy = str2num(answer{2}); 
train_epoch = str2num(answer{3}); 
Stru_Neur = str2num(answer{4}); 
Char_size = str2num(answer{5}); 
noise_range = str2num(answer{6}); 
max_test = str2num(answer{7}); 
 
% Зчитування бінарних матриць символів і формування цільових векторів 
alphabet = dlmread(Input_File,';')'; 
targets = eye(size(alphabet,2)); 
 
% Створення трирівневого персептрона 35-5-10 з активацією logsig 
net = newff(minmax(alphabet),Stru_Neur(2:3),{'logsig' 'logsig'},'traingdx'); 
net.LW{2,1} = net.LW{2,1}*0.001; 
net.b{2} = net.b{2}*0.01; 
 
% Налаштування параметрів навчання за критерієм SSE 
net.performFcn = 'sse'; 
net.trainParam.goal = train_accuracy; 
net.trainParam.show = 20; 
net.trainParam.epochs = train_epoch; 
net.trainParam.mc = 0.95; 
 
P = alphabet; 
T = targets; 
[net,tr] = train(net,P,T); 
 
% Тестування розпізнавання при різних рівнях шуму 
network1 = []; 
for noiselevel = noise_range 
  fprintf('Testing networks with noise level of %.2f.\n',noiselevel); 
  errors1 = 0; 
  for l=1:max_test 
    P = noisy(alphabet,noiselevel); 
    A = sim(net,P); 
    AA = compet(A); 
    errors1 = errors1 + sum(sum(abs(AA-T))); 
    f=figure('name',sprintf('Noise level=%d   Test=%d',noiselevel,l),'color',[1 1 0.6]); 
    for i=1:size(P,2)  
       subplot(size(P,2),3,i*3-3+1);  
       letplot(alphabet(:,i),Char_size(1),Char_size(2));  
       subplot(size(P,2),3,i*3-3+2);  
       letplot(P(:,i),Char_size(1),Char_size(2));  
       subplot(size(P,2),3,i*3-3+3);  
       [temp,r]=max(AA(:,i)); 
       letplot(alphabet(:,r),Char_size(1),Char_size(2)); 
    end 
    drawnow; 
  end 
  network1 = [network1 100-(errors1/(max_test*size(alphabet,2)))*100]; 
end 
 
% Побудова графіка залежності точності розпізнавання від рівня шуму 
figure; 
plot(noise_range,network1,'-'); 
title('Percentage of Recognition'); 
xlabel('Noise Level'); 
ylabel('Percent of recognition'); 
z=toc; 
