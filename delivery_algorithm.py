from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np
import datetime

def main():
    num_points = 30
    num_vehicles = 8
    vehicle_capacity = 100
    depot_index = 0

    np.random.seed(42)
    points = np.random.rand(num_points, 2) * 100

    dist_matrix = np.zeros((num_points, num_points))
    for i in range(num_points):
        for j in range(num_points):
            dist_matrix[i, j] = np.linalg.norm(points[i] - points[j])

    def get_time_matrix(dist_matrix):
        base_speed = 40.0  # км/ч
        return (dist_matrix / base_speed) * 60  # в минутах

    demands = np.random.randint(1, 10, num_points)
    demands[depot_index] = 0

    time_windows = []
    for i in range(num_points):
        if i == depot_index:
            time_windows.append((0, 480))  
        else:
            start = np.random.randint(60, 300)  
            end = start + np.random.randint(100, 400) 
            time_windows.append((start, end))

    service_times = np.random.randint(5, 15, num_points)
    service_times[depot_index] = 0

    time_matrix = get_time_matrix(dist_matrix)

    print("Проверка данных:")
    print(f"Максимальное время в матрице: {np.max(time_matrix):.2f} мин")
    print(f"Минимальное время в матрице: {np.min(time_matrix):.2f} мин")
    print(f"Максимальный спрос: {np.max(demands)}")
    print(f"Максимальное время окна: {max(tw[1] for tw in time_windows)} мин\n")

    def create_data_model():
        return {
            'time_matrix': time_matrix.tolist(),
            'time_windows': time_windows,
            'demands': demands.tolist(),
            'service_times': service_times.tolist(),
            'vehicle_capacities': [vehicle_capacity] * num_vehicles,
            'num_vehicles': num_vehicles,
            'depot': depot_index
        }

    data = create_data_model()

    manager = pywrapcp.RoutingIndexManager(
        len(data['time_matrix']),
        data['num_vehicles'],
        data['depot']
    )
    routing = pywrapcp.RoutingModel(manager)

    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(data['time_matrix'][from_node][to_node] + data['service_times'][from_node])

    transit_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    time_dimension = routing.AddDimension(
        transit_callback_index,
        60,  
        480, 
        False, 
        'Time'
    )
    time_dimension = routing.GetDimensionOrDie('Time')

    for location_idx, time_window in enumerate(data['time_windows']):
        if location_idx == data['depot']:
            continue
        
        index = manager.NodeToIndex(location_idx)
        if time_window[1] < time_window[0]:
            print(f"Ошибка: некорректное временное окно для точки {location_idx}")
            continue
            
        time_dimension.CumulVar(index).SetRange(time_window[0], time_window[1])

    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return data['demands'][from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  
        data['vehicle_capacities'],
        True,  
        'Capacity'
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromSeconds(10)

    solution = routing.SolveWithParameters(search_parameters)

    if solution:
        print("\nРешение найдено!")
        print(f"Общее время: {solution.ObjectiveValue():.2f} мин\n")
        
        for vehicle_id in range(data['num_vehicles']):
            index = routing.Start(vehicle_id)
            route_load = 0
            route_str = f"ТС {vehicle_id}: "
            time_var = time_dimension.CumulVar(index)
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                route_load += data['demands'][node_index]
                route_str += f"{node_index} -> "
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                time_var = time_dimension.CumulVar(index)
            
            node_index = manager.IndexToNode(index)
            route_str += f"{node_index}"
            print(route_str)
            print(f"  Груз: {route_load}/{vehicle_capacity}")
            
            if solution.Min(time_var) == solution.Max(time_var):
                print(f"  Время: {solution.Min(time_var)} мин\n")
            else:
                print(f"  Время: {solution.Min(time_var)}-{solution.Max(time_var)} мин (не фиксировано)\n")
    else:
        print("\nРешение не найдено. Попробуйте:")
        print("- Увеличить количество транспортных средств")
        print("- Расширить временные окна")
        print("- Увеличить грузоподъемность")
        print("- Увеличить время поиска решения")

if __name__ == "__main__":
    main()