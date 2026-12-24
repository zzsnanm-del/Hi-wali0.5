/**
 * @file main.cpp
 * @brief C++17 二维栅格地图规划基础算法离线实现（个人独立编写）。
 *
 * 包含四大核心组件：
 *  1. GridMap          : 二维占据栅格存储与边界/邻域查询（x 为列向右，y 为行向下）；
 *  2. inflateObstacles : 圆形结构元障碍物膨胀（支持浮点半径 r）；
 *  3. computeEDT       : 二维欧氏距离变换（Euclidean Distance Transform）；
 *  4. dijkstra         : 基于最小堆优先队列的栅格最短路径搜索与路径回溯。
 *
 * 编译运行：g++ -std=c++17 -O2 main.cpp -o grid_demo && ./grid_demo
 */
#include<iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <queue>
#include <functional>
#include <utility>
using namespace std;


struct Point
{
    int x;
    int y;
};
class GridMap{
    private:
        int Height;
        int Width;
        vector<int> index;
    public:
        GridMap(int initialWidth, int initialHeight)
            : Height(initialHeight),
            Width(initialWidth),
            index(initialWidth * initialHeight, 0){}
        int getWidth() const
        {
            return Width;
        }
        int getHeight() const
        {
            return Height;
        }
        int getSize() const
        {
            return Height*Width;
        }
        // x 是列号（沿宽度向右），y 是行号（沿高度向下），都从 0 开始。
        void setObstacle(int x, int y)
        {
            if (inBounds(x, y))
                index[y * Width + x] = 1;
        }
        void printMap() const
        {
            for(int y=0;y<Height;y++)
            {
                for(int x=0;x<Width;x++)
                {
                    cout << index[y * Width + x];
                    if(x!=Width-1)
                        cout<<" ";
                }
                cout<<endl;
            }
        }
        bool isObstacle(int x, int y) const
        {
            return inBounds(x, y) && index[y * Width + x] == 1;
        }
        bool inBounds(int x, int y) const
        {
            return (x<Width&&x>=0)&&(y>=0&&y<Height);
        }
        bool isFree(int x, int y) const
        {
            return inBounds(x, y) && index[y * Width + x] == 0;
        }
        vector<Point> getNeighbors(int x, int y) const
        {
            vector<Point> neighbors;
            vector<Point> directions = {
                {0, -1},
                {0, 1},
                {-1, 0},
                {1, 0}
            };
            for (const auto& dir : directions)
            {
                int nx = x + dir.x;
                int ny = y + dir.y;

                if (isFree(nx, ny))
                {
                    neighbors.push_back({nx, ny});
                }
            }
            return neighbors;
        }
        void inflateObstacles(double radius)
        {
            // 保存原始地图
            vector<int> original = index;

            // 确定搜索范围
            int range = ceil(radius);

            // 遍历整张地图
            for (int y = 0; y < Height; y++)
            {
                for (int x = 0; x < Width; x++)
                {
                    // 跳过空闲格子
                    if (original[y * Width + x] == 0)
                        continue;

                    // 遍历障碍物周围的格子
                    for (int dy = -range; dy <= range; dy++)
                    {
                        for (int dx = -range; dx <= range; dx++)
                        {
                            int nx = x + dx;
                            int ny = y + dy;

                            // 跳过地图外的格子
                            if (!inBounds(nx, ny))
                                continue;

                            // 判断是否在圆形膨胀范围内
                            if (dx * dx + dy * dy <= radius * radius)
                            {
                                setObstacle(nx, ny);
                            }
                        }
                    }
                }
            }
        }
        vector<double> computeEDT() const
        {
            const double INF = numeric_limits<double>::infinity();

            vector<double> horizontal(Width * Height, INF);
            vector<double> distance(Width * Height, INF);

            // 第一阶段：计算水平距离
            for (int y = 0; y < Height; y++)
            {
                // 从左向右扫描
                for (int x = 0; x < Width; x++)
                {
                    int id = y * Width + x;

                    if (isObstacle(x, y))
                    {
                        horizontal[id] = 0;
                    }
                    else if (x > 0)
                    {
                        horizontal[id] = horizontal[id - 1] + 1;
                    }
                }

                // 从右向左扫描
                for (int x = Width - 2; x >= 0; x--)
                {
                    int id = y * Width + x;

                    horizontal[id] = min(
                        horizontal[id],
                        horizontal[id + 1] + 1
                    );
                }
            }

            // 第二阶段：计算二维欧氏距离
            for (int y = 0; y < Height; y++)
            {
                for (int x = 0; x < Width; x++)
                {
                    int id = y * Width + x;

                    for (int k = 0; k < Height; k++)
                    {
                        double dx = horizontal[k * Width + x];
                        double dy = y - k;

                        double d = sqrt(dx * dx + dy * dy);

                        distance[id] = min(distance[id], d);
                    }
                }
            }

            return distance;
        }
};
vector<Point> dijkstra(const GridMap& map,
                       Point start,
                       Point goal)
{
    // 1. 检查起点和终点
    if (!map.isFree(start.x, start.y) ||
        !map.isFree(goal.x, goal.y))
        return {};

    // 2. 将二维坐标转换为一维下标
    int w = map.getWidth();

    int s = start.y * w + start.x;
    int g = goal.y * w + goal.x;

    // 3. 初始化距离数组和父节点数组
    const int INF = numeric_limits<int>::max();

    vector<int> dist(map.getSize(), INF);
    vector<int> parent(map.getSize(), -1);

    // 4. 创建最小优先队列
    using Entry = pair<int, int>;

    priority_queue<Entry, vector<Entry>, greater<Entry>> open;

    // 5. 将起点加入队列
    dist[s] = 0;
    open.push({0, s});

    // 6. 开始搜索
    while (!open.empty())
    {
        // 取出累计代价最小的节点
        auto [cost, u] = open.top();
        open.pop();

        // 跳过已经过期的记录
        if (cost != dist[u])
            continue;

        // 已经到达终点
        if (u == g)
            break;

        // 遍历当前节点的邻居
        for (Point p : map.getNeighbors(u % w, u / w))
        {
            int v = p.y * w + p.x;

            // 每移动一个格子的代价为1
            int nextCost = cost + 1;

            // 发现了一条更短的路径
            if (nextCost < dist[v])
            {
                dist[v] = nextCost;
                parent[v] = u;

                open.push({nextCost, v});
            }
        }
    }

    // 7. 目标不可达
    if (dist[g] == INF)
        return {};

    // 8. 路径回溯
    vector<Point> path;

    for (int u = g; u != -1; u = parent[u])
    {
        path.push_back({u % w, u / w});
    }

    // 9. 反转路径，得到从起点到终点的顺序
    reverse(path.begin(), path.end());

    return path;
}
int main()
{
    GridMap map(11, 11);

    map.setObstacle(5, 5);

    cout << "Original Map:" << endl;
    map.printMap();

    map.inflateObstacles(2.5);

    cout << "Inflated Map:" << endl;
    map.printMap();

    return 0;
}
