import numpy as np
class TSP_Utils:
    """Chứa các hàm tiện ích cho TSP và thuật toán 2-opt."""

    @staticmethod
    def calculate_distance_matrix(coords):
        """Khởi tạo Ma trận Khoảng cách từ Ma trận Tọa độ (x, y)."""
        num_cities = coords.shape[0]
        dist_matrix = np.zeros((num_cities, num_cities))
        for i in range(num_cities):
            for j in range(i + 1, num_cities):
                dist = np.linalg.norm(coords[i] - coords[j])
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
        return dist_matrix

    @staticmethod
    def calculate_tour_cost(tour, dist_matrix):
        """Tính tổng chi phí (độ dài) của một chu trình."""
        cost = 0
        num_cities = len(tour)
        for i in range(num_cities):
            start_city = tour[i]
            end_city = tour[(i + 1) % num_cities] 
            cost += dist_matrix[start_city, end_city]
        return cost

    @staticmethod
    def two_opt_swap(tour, i, j):
        """Thực hiện phép đổi chỗ (swap) 2-opt bằng cách đảo ngược đoạn [i+1, j]."""
        if i >= j:
            i, j = j, i
            
        tour_list = list(tour) 
        # Đảo ngược đoạn tour_list[i+1] đến tour_list[j]
        new_tour = tour_list[:i+1] + tour_list[i+1:j+1][::-1] + tour_list[j+1:]
        return new_tour

    @staticmethod
    def two_opt_optimization(tour, dist_matrix):
        """Áp dụng phép tối ưu 2-opt cho đến khi không còn cải thiện nào."""
        num_cities = len(tour)
        best_tour = list(tour)
        improved = True
        
        while improved:
            improved = False
            best_cost = TSP_Utils.calculate_tour_cost(best_tour, dist_matrix)
            
            for i in range(num_cities - 2):
                for j in range(i + 2, num_cities): 
                    new_tour = TSP_Utils.two_opt_swap(best_tour, i, j) 
                    new_cost = TSP_Utils.calculate_tour_cost(new_tour, dist_matrix)
                    
                    if new_cost < best_cost:
                        best_tour = new_tour
                        best_cost = new_cost
                        improved = True
                        break 
                if improved:
                    break
                    
        return best_tour
class HybridGeneticAlgorithm:
    """Thuật toán lai (HGA) kết hợp GA và 2-opt cho TSP."""
    def __init__(self, dist_matrix, pop_size=100, max_generations=500, mutation_rate=0.05):
        self.dist_matrix = dist_matrix
        self.num_cities = dist_matrix.shape[0]
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        self.best_tour = None
        self.best_cost = float('inf')

    def initialize_population(self):
        """Khởi tạo quần thể ban đầu với các chu trình ngẫu nhiên."""
        population = []
        cities = list(range(self.num_cities))
        for _ in range(self.pop_size):
            np.random.shuffle(cities) 
            population.append(list(cities))
        return population

    def evaluate_population(self, population):
        """Tính chi phí (Fitness) cho mỗi cá thể."""
        costs = [TSP_Utils.calculate_tour_cost(tour, self.dist_matrix) for tour in population]
        fitnesses = [1.0 / cost for cost in costs]
        return costs, fitnesses

    def selection(self, population, fitnesses):
        """Tuyển chọn bằng phương pháp Tournament Selection."""
        selected_parents = []
        tournament_size = 5 
        
        for _ in range(self.pop_size):
            participants_indices = np.random.choice(self.pop_size, tournament_size, replace=False)
            best_participant_index = participants_indices[np.argmax([fitnesses[i] for i in participants_indices])]
            selected_parents.append(population[best_participant_index])
        
        return selected_parents

    def ordered_crossover(self, parent1, parent2):
        """Toán tử lai ghép Order Crossover (OX)."""
        size = self.num_cities
        start, end = sorted(np.random.choice(size, 2, replace=False))
        
        child = [None] * size
        child[start:end+1] = parent1[start:end+1]
        
        p2_idx = (end + 1) % size
        c_idx = (end + 1) % size
        
        while None in child:
            p2_city = parent2[p2_idx]
            
            if p2_city not in child:
                child[c_idx] = p2_city
                c_idx = (c_idx + 1) % size
            p2_idx = (p2_idx + 1) % size
            
        return child

    def swap_mutation(self, tour):
        """Toán tử đột biến Swap Mutation (Hoán đổi 2 vị trí)."""
        tour_list = list(tour) 
        if np.random.rand() < self.mutation_rate:
            idx1, idx2 = np.random.choice(self.num_cities, 2, replace=False)
            tour_list[idx1], tour_list[idx2] = tour_list[idx2], tour_list[idx1]
        return tour_list

    def run(self):
        """Thực thi thuật toán HGA."""
        population = self.initialize_population()
        
        print(f"Bắt đầu HGA với {self.num_cities} thành phố...")
        
        for gen in range(self.max_generations):
            costs, fitnesses = self.evaluate_population(population)
            
            current_best_index = np.argmin(costs)
            current_best_cost = costs[current_best_index]
            
            if current_best_cost < self.best_cost:
                self.best_cost = current_best_cost
                self.best_tour = population[current_best_index]
            
            parents = self.selection(population, fitnesses)
            new_population = []
            
            num_children = self.pop_size
            for i in range(0, num_children, 2):
                p1 = parents[i]
                p2 = parents[(i + 1) % self.pop_size]
                
                child1 = self.ordered_crossover(p1, p2)
                child2 = self.ordered_crossover(p2, p1)
                
                child1 = self.swap_mutation(child1)
                child2 = self.swap_mutation(child2)
                
                new_population.extend([child1, child2])

            new_population = new_population[:self.pop_size]

            optimized_population = []
            for tour in new_population:
                optimized_tour = TSP_Utils.two_opt_optimization(tour, self.dist_matrix)
                optimized_population.append(optimized_tour)

            population = optimized_population
            
            current_pop_costs = [TSP_Utils.calculate_tour_cost(t, self.dist_matrix) for t in population]
            if self.best_cost < max(current_pop_costs):
                 worst_idx = np.argmax(current_pop_costs)
                 population[worst_idx] = list(self.best_tour)
                 
            if gen % 50 == 0 or gen == self.max_generations - 1:
                print(f"Thế hệ {gen+1}/{self.max_generations}: Chi phí tốt nhất hiện tại = {self.best_cost:.2f}")

        return self.best_tour, self.best_cost


# --- 3. PHẦN THỰC THI CHÍNH (ĐÃ SỬA LỖI NHẬP LIỆU) ---

if __name__ == "__main__":
    
    # 1. Nhập lựa chọn
    while True:
        try:
            lc = int(input('Chọn loại input (1: Tọa độ (x,y), 2: Ma trận Khoảng cách): '))
            if lc in [1, 2]:
                break
            else:
                print("Vui lòng nhập 1 hoặc 2.")
        except ValueError:
            print("Lựa chọn không hợp lệ. Vui lòng nhập số.")

    # 2. Nhập kích thước ma trận/số thành phố
    while True:
        try:
            n = int(input("Nhập số lượng thành phố N: "))
            if n > 1:
                break
            else:
                print("Số thành phố phải lớn hơn 1.")
        except ValueError:
            print("Số lượng thành phố không hợp lệ. Vui lòng nhập số nguyên.")
            
    # 3. Nhập dữ liệu ma trận
    matrix_list = []
    if lc == 1:
        print(f"Nhập {n} dòng, mỗi dòng là tọa độ x và y cách nhau bằng dấu cách (ví dụ: 10 20):")
        cols = 2
    else:
        print(f"Nhập ma trận khoảng cách {n}x{n}, mỗi hàng cách nhau bằng dấu cách:")
        cols = n
        
    for i in range(n):
        while True:
            try:
                # Sử dụng .split() để tách các giá trị
                row_input = input(f"Dòng {i} (số lượng {cols} giá trị): ").split()
                row = [float(x) for x in row_input]
                if len(row) == cols:
                    matrix_list.append(row)
                    break
                else:
                    print(f"Lỗi: Cần {cols} giá trị, bạn đã nhập {len(row)} giá trị. Vui lòng nhập lại.")
            except ValueError:
                print("Lỗi: Giá trị nhập vào không phải là số. Vui lòng nhập lại.")

    # 4. Xử lý và Chạy Thuật toán
    input_array = np.array(matrix_list)

    if lc == 1:
        # Input là Tọa độ: Tính Ma trận Khoảng cách
        if input_array.shape[1] != 2:
            print("Lỗi: Ma trận tọa độ phải có 2 cột (x, y). Dừng chương trình.")
            exit()
        print("\nĐang tính Ma trận Khoảng cách từ Tọa độ...")
        final_dist_matrix = TSP_Utils.calculate_distance_matrix(input_array)
    else:
        # Input là Ma trận Khoảng cách
        if input_array.shape != (n, n):
            print("Lỗi: Ma trận khoảng cách phải là NxN. Dừng chương trình.")
            exit()
        final_dist_matrix = input_array

    # 5. Thiết lập thông số và Chạy HGA
    # Tùy chỉnh thông số dựa trên số lượng thành phố
    HGA_pop_size = max(50, n * 10)
    HGA_gens = 500 if n > 10 else 100 
    
    print("\n========================================================")
    print(f"Khởi chạy HGA với N={n}, Pop={HGA_pop_size}, Gens={HGA_gens}")
    print("========================================================")

    hga = HybridGeneticAlgorithm(
        dist_matrix=final_dist_matrix, 
        pop_size=HGA_pop_size, 
        max_generations=HGA_gens
    )
    best_tour, best_cost = hga.run()

    print("\n========================================================")
    print("✨ KẾT QUẢ CUỐI CÙNG:")
    print(f"  Chu trình tốt nhất (Thứ tự các thành phố): {best_tour}")
    print(f"  Tổng chi phí (Chiều dài đường đi): {best_cost:.2f}")
    print("========================================================")