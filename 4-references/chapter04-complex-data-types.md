# 第四章 复杂数据类型

> 课程: 统计模型 (北京理工大学)

## type 函数

每个数据都有一个类型, 可以使用内置的 `type` 函数返回任何表达式的计算结果所属的数据类型.

```python
type(5)        # int
type(5.)       # float
type(5.0)      # float
type(5/1)      # float（两个整数相除，即使能够整除，结果一定是浮点数）
type(5//2)     # int
type(2+2j)     # complex
type('5')      # str
type(['A', 'B'])         # list
type(('A', 'B'))         # tuple
type({'Name': 'A'})      # dict
type(abs)      # builtin_function_or_method
type(max)      # builtin_function_or_method
type(len)      # builtin_function_or_method
```

注意:`type` 函数先计算表达式的最终值, 返回最终值的类型. 浮点数和整数的区别之一就是浮点数有小数点, 整数没有.

## 列表 list

列表是 Python 中非常基本的数据结构, 支持字符, 数字, 字符串, 列表 (即嵌套). 列表的数据项不需要具有相同的类型. 列表用 `[]` 标识, 是一种有序的集合, 可以随时添加和删除其中的元素. 每个元素分配一个索引, 第一个索引是 0.

切割列表用 `[头下标:尾下标]`. Python 列表有 2 种取值顺序: 头下标从左到右索引默认以 0 开始, 尾下标最大范围是字符串长度少 1; 头下标从右到左索引默认以 -1 开始. 头下标和尾下标都可以为空表示取到头或尾.

### 索引

```python
mylist = ['LEE', 123, 3.1, 'LILY']
mylist[0]       # 'LEE'
mylist[1]       # 123
mylist[2]       # 3.1
mylist[3]       # 'LILY'
mylist[-1]      # 'LILY'（最后一个元素）
mylist[-2]      # 3.1
mylist[-3]      # 123
mylist[0][2]    # 'E'（字符串 'LEE' 的第 2 个字符）
```

当索引超出范围时, Python 会报 IndexError 错误. 最后一个元素的索引是 `len(list)-1`.

### 切片

```python
mylist[1:3]     # [123, 3.1]（第 2 个至第 3 个元素）
mylist[2:]      # [3.1, 'LILY']（第 3 个至末尾）

my_family = ['爷爷', '奶奶', '爸爸', '妈妈', '我']
len(my_family)        # 5
my_family[0]          # '爷爷'
my_family[-1]         # '我'
my_family[1:4]        # ['奶奶', '爸爸', '妈妈']
my_family[-4:-1]      # ['奶奶', '爸爸', '妈妈']
```

### 重复, 组合与嵌套

```python
my_family * 2     # 列表被重复两次
[1,2,3] + [4,5,6] # [1, 2, 3, 4, 5, 6]（两个列表组合）

tinylist = [123, '321']
comblist = mylist + tinylist   # ['LEE', 123, 3.1, 'LILY', 123, '321']
newlist = [mylist, tinylist]   # [['LEE', 123, 3.1, 'LILY'], [123, '321']]（嵌套）

len(mylist)   # 4
len([])       # 0
```

### 增删改

列表是可变的有序表:

```python
mylist.append('DUDU')            # 追加元素到末尾
mylist.insert(1, 'flower')       # 插入到指定位置（索引 1）
del mylist[1]                    # 按索引删除元素
mylist.pop()                     # 删除末尾元素并返回该元素
mylist.pop(1)                    # 删除指定位置（索引 i）的元素
mylist[1] = 2 + 1j               # 替换指定索引位置的元素（数据类型可以不同）
```

### 常用列表函数与方法

| 函数 | 描述 |
|---|---|
| `len(list)` | 列表元素个数 |
| `max(list)` | 返回列表元素最大值 |
| `min(list)` | 返回列表元素最小值 |
| `list(seq)` | 将元组转换为列表 |

| 方法 | 描述 |
|---|---|
| `list.append(obj)` | 在列表末尾添加新的对象 |
| `list.count(obj)` | 统计某个元素在列表中出现的次数 |
| `list.extend(seq)` | 在列表末尾一次性追加另一个序列中的多个值 |
| `list.index(obj)` | 从列表中找出某个值第一个匹配项的索引位置 |
| `list.insert(index,obj)` | 将对象插入列表 |
| `list.pop(index=-1)` | 移除列表中的一个元素 (默认最后一个) 并返回该元素的值 |
| `list.remove(obj)` | 移除列表中某个值的第一个匹配项 |
| `list.reverse()` | 反向列表中元素 |
| `list.sort(...)` | 对原列表进行排序 |

**三个删除操作的区别**:`remove` 移除的是列表中首个符合条件的元素, 并不删除特定的索引;`del` 删除是按索引来的;`pop` 和 `del` 比较接近, 都按索引删除, 但 `pop` 的返回值可以赋值给其他变量.

```python
a = [1, 2, 3, 5, 4, 2, 6]
del a[5]          # [1, 2, 3, 5, 4, 6]

a = [1, 2, 3, 5, 4, 2, 6]
a.remove(a[5])    # 移除首个等于 a[5]=2 的元素 → [1, 3, 5, 4, 2, 6]

n = [1, 2, 2, 3, 4, 5]
n.remove(3)       # [1, 2, 2, 4, 5]
```

### 练习: 矩阵对角线

```python
L = [
['A', 'B', 'C', 'D'],
['E', 'F', 'G', 'H'],
['I', 'J', 'K', 'L'],
['M', 'N', 'O', 'P'],
]
L[0][0]    # 'A'
L[2][2]    # 'K'
D = L[0][0] + L[1][1] + L[2][2] + L[3][3]   # 'AFKP'
```

(注意: 字符串 D 不能用 `D.insert(0, 'HHHH')`, 因为字符串没有 insert 方法.)

## 元组 tuple

元组用圆括号 `()` 标识, 列表用方括号 `[]` 标识. 元组和列表非常类似, 但**元组一旦初始化就不能修改**. 因此元组没有 `append()`,`insert()` 这样的方法, 也不能赋值成另外的元素.

```python
mytuple = ('LEE', 123, 3.1, 'LILY')

null = ()
len(null)    # 0（空元组）
```

### 单元素元组的歧义

```python
ten = (10)
type(ten)    # int（不是元组！圆括号既可表示 tuple，又可表示数学公式中的小括号）

ten = (10,)
type(ten)    # tuple（必须加一个逗号来消除歧义）
```

### 嵌套修改

元组的一级元素不可被修改, 增加, 删除, 但是可以修改二级后的列表或者字典:

```python
tu = ("alex", [11, 22, {"k1": 'v1', "k2": ["v2", "v3"]}, 44])
tu[1][2]["k2"].append("v4")
# tu[1][2]["k2"] 变为 ["v2", "v3", "v4"]
```

## 字典 dict

字典是一种非常灵活的可变容器模型, 可存储任意类型对象. 与列表/元组的两个区别:

1. 列表或元组是有序的对象集合, 字典是无序的对象集合;
2. 字典中的元素是通过**键**而不是位置来提取的.

字典用花括号 `{}` 识别, 由索引 (key) 和它对应的值 value 组成. 每个键与对应的值对用冒号分割, 每个键值对之间用逗号分割. 键一般是唯一的, 如果重复定义键, 最后出现的键的值会自动替换前面的. 值不需要唯一.

### 创建与提取

```python
mydict = {'Name': 'LEE'}
mydict = {'Name': ['LEE', 'Lily']}
mydict['Name']        # ['LEE', 'Lily']
mydict['Name'][0]     # 'LEE'

dict = {'统计学': ['数理统计', '经济统计', '应用统计']}
dict['统计学'][1]     # '经济统计'

dict = {'统计学': ['数理统计', '应用统计'], '数学': ['应用数学', '基础数学']}
dict['数学']          # ['应用数学', '基础数学']
```

键必须不可变, 可以用数字, 字符串或元组充当, 但键不可以用列表:

```python
mydict = {}
mydict['one'] = "This is one"
mydict[2] = "This is two"
mydict          # {2: 'This is two', 'one': 'This is one'}
mydict[2]       # 'This is two'（输出键为 2 的值，并不是第 2 个位置的元素）
```

### 键值操作

```python
dict.keys()      # dict_keys([...])
dict.values()    # dict_values([...])
dict.items()     # 以列表返回可遍历的 (键, 值) 元组数组

dict = {'姓名': '小朱', '学历': '博士', '性别': '男'}
dict['姓名'] = '老朱'    # 修改键值
dict['学历'] = '研究生'
```

### 删除

```python
del dict['性别']        # 按键删除
dict.pop('性别')        # 删除键并返回被删除的值
dict.clear()            # 清空字典所有条目 → {}
del dict                # 直接删除整个字典
```

### 常用字典操作

| 函数 | 描述 |
|---|---|
| `len(dict)` | 计算字典元素个数, 即键的总数 |
| `str(dict)` | 输出字典可打印的字符串表示 |
| `type(variable)` | 返回输入的变量类型 |
| `dict.clear()` | 删除字典内所有元素 |
| `dict.copy()` | 返回一个字典的浅复制 |
| `dict.fromkeys(seq[,val])` | 创建新字典, 以序列 seq 中元素做键, val 为初始值 |
| `dict.get(key,default=None)` | 返回指定键的值, 如果值不在字典中返回 default 值 |
| `dict.items()` | 以列表返回可遍历的 (键, 值) 元组数组 |
| `dict.keys()` | 以列表返回一个字典所有的键 |
| `dict.setdefault(key,default=None)` | 和 get() 类似, 但如果键不存在, 将会添加键并将值设为 default |
| `dict.update(dict2)` | 把字典 dict2 的键/值对更新到 dict 里 |
| `dict.values()` | 以列表返回字典中的所有值 |
| `pop(key[,default])` | 删除字典给定键 key 所对应的值, 返回被删除的值 |
| `popitem()` | 随机返回并删除字典中的一对键和值 |

## 数组 (numpy array)

数组的概念与线性代数中的向量比较接近, 但数组可以包含字符串, 也可以包含其他类型的数值数据, **单个数组只能包含单一类型的数据** (这是和列表, 元组不一样的地方).

使用 `make_array` 函数创建数组 (等价于 `np.asarray`):

```python
import numpy as np
make_array = lambda *args: np.asarray(args)
```

### 基本例子

```python
baseline_high = 14.48
highs = make_array(baseline_high - 0.880, baseline_high - 0.093,
                   baseline_high + 0.105, baseline_high + 0.684)
# array([13.6, 14.387, 14.585, 15.164])

highs[1]      # 14.387（索引访问）

sum(highs) / len(highs)    # 14.43400000000001（平均值）

(9/5) * highs + 32         # array([56.48, 57.8966, 58.253, 59.2952])（数组与单个数组合，作用于每个元素）
```

**与 tuple 的对比**: 元组不能整体与数相乘加 (如 `(9/5) * highs_tuple + 32` 不能执行), 数组可以.

### 数组间运算

```python
baseline_low = 3.00
lows = baseline_low + make_array(-0.872, -0.629, -0.126, 0.728)
# array([2.128, 2.371, 2.874, 3.728])

# 对应元素相减求温差（作业：用数组直接做，不用逐元素写）
# highs - lows
```

### 数组方法与 numpy 函数

```python
highs.size      # 4
highs.sum()     # 57.73600000000004
highs.mean()    # 14.434000000000001
np.diff(highs)  # array([0.787, 0.198, 0.579])（相邻元素做差）
```

numpy 模块中常用的数组操作函数:

| 函数 | 描述 |
|---|---|
| `np.prod` | 将所有元素相乘 |
| `np.sum` | 将所有元素相加 |
| `np.all` | 检验所有元素是否都为真值 (或都为非 0 元素) |
| `np.any` | 检验是否至少有一个元素为真值 (或至少有一个非 0 元素) |
| `np.count_nonzero` | 计算非 0 元素的个数 |
| `np.diff` | 相邻元素做差 |
| `np.round` | 将每个元素四舍五入到最接近的整数 |
| `np.cumprod` | 累乘: 将每个元素乘到一起 |
| `np.cumsum` | 累加: 将每个元素加到一起 |
| `np.exp` | 返回每个元素的 e 的幂次方 |
| `np.log` | 返回每个元素的以 e 为底的对数函数值 |
| `np.sqrt` | 返回每个元素的开方值 |
| `np.sort` | 对元素进行排序 |

字符串也可以当成数组, 调用 `numpy.char` 下的函数进行操作:

| 函数 | 描述 |
|---|---|
| `np.char.lower` | 小写每个元素 |
| `np.char.upper` | 大写每个元素 |
| `np.char.strip` | 删除每个元素开头或结尾的空格 |
| `np.char.isalpha` | 判断每个元素是否都是字母 |
| `np.char.isnumeric` | 判断每个元素是否都是数字 |
| `np.char.count` | 计算被搜索的字符串出现在数组中的次数 |
| `np.char.find` | 每个元素中被搜索字符串第一次出现的位置 |
| `np.char.rfind` | 每个元素中被搜索字符串最后一次出现的位置 |
| `np.char.startswith` | 每个元素是否以被搜索的字符串开头 |

### arange 范围函数

"范围"函数产生一个数组, 按照递增或递减的顺序排列, 每个元素按照一定的间隔分开.

- 一个参数: 默认为终止值 (不含), start=0, step=1;
- 两个参数: 起始值, 终止值 (不含), step=1;
- 三个参数: 起始值, 终止值 (不含), 步长.

```python
np.arange(5)            # array([0, 1, 2, 3, 4])
np.arange(3, 9)         # array([3, 4, 5, 6, 7, 8])
np.arange(3, 30, 5)     # array([3, 8, 13, 18, 23, 28])
np.arange(1.5, -2, -0.5)  # array([1.5, 1. , 0.5, 0. , -0.5, -1. , -1.5])
```

### 案例: Leibniz 公式计算 π

$$\pi=4\left(1-\frac{1}{3}+\frac{1}{5}-\frac{1}{7}+\frac{1}{9}-\frac{1}{11}+\cdots\right)$$

改写为 (先加所有正项, 再减所有负项的和):

$$\pi=4\left(1+\frac{1}{5}+\frac{1}{9}+\frac{1}{13}+\cdots\right)-4\left(\frac{1}{3}+\frac{1}{7}+\frac{1}{11}+\cdots\right)$$

```python
positive_term_denominators = np.arange(1, 1e6, 4)
positive_terms = 1 / positive_term_denominators
negative_terms = 1 / (positive_term_denominators + 2)
4 * (sum(positive_terms) - sum(negative_terms))
# 3.1415906535890485（非常接近 π）
```

### 案例: Wallis 公式计算 π

$$\pi=2\cdot\left(\frac{2}{1}\cdot\frac{2}{3}\cdot\frac{4}{3}\cdot\frac{4}{5}\cdot\frac{6}{5}\cdot\frac{6}{7}\cdots\right)$$

调整为:

$$\pi=2\cdot\left(\frac{2}{1}\cdot\frac{4}{3}\cdot\frac{6}{5}\cdots\frac{10^{6}}{999999}\right)\left(\frac{2}{3}\cdot\frac{4}{5}\cdot\frac{6}{7}\cdots\frac{10^{6}}{10^{6}+1}\right)$$

```python
even = np.arange(2, 1000001, 2)
one_below_even = even - 1
one_above_even = even + 1
2 * np.prod(even/one_below_even) * np.prod(even/one_above_even)
# 3.1415910827951143（小数点前 5 位正确）
```

### 参考

关于 Numpy 模块完整, 系统的操作手册, 可以参考 https://docs.scipy.org/doc/numpy/reference/. 学习这些手册虽然重要, 但不需要记住全部命令, 只需要知道 Python 数组操作有相应功能即可, 需要时再查询.
