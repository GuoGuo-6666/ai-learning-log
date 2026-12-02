#include <iostream>
#include <string>
 
using namespace std;

int main(){
    int age = 20;
    double price =  12.5;
    char grade = 'A';
    bool isRx = true;
    string name = "阿司匹林";

    cout << "整数: " << age << endl;
    cout << "小数: " << price << endl;
    cout << "字符 : " << grade << endl;
    cout << "布尔 : " << isRx << endl;
    cout << "字符串: " << name << endl; // 有汉字的情况需要更换编译器
// g++ basic.cpp -o basic -fexec-charset=GBK
    return 0;
    
}