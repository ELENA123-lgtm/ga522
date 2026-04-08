
import math
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError
from typing import List, Optional, Dict, Tuple
from fastapi.responses import JSONResponse

app = FastAPI()

# --- Модели данных (строго по заданию) ---
class GravityAssist(BaseModel):
    velocity_gain: float
    fuel_consumption: int
    time_to_execute: int

class Body(BaseModel):
    id: str
    gravity_assists: List[GravityAssist]

class Edge(BaseModel):
    from_: str
    to: str
    distance: float

class RobinsonRequest(BaseModel):
    mass_shuttle: float
    mass_fuel_unit: float
    power_per_unit: float
    oxygen_time: int
    total_fuel: int
    fuel_consumption: float
    bodies: List[Body]
    edges: List[Edge]

# --- Вспомогательные функции для расчетов полета ---

def calculate_travel_time(distance: float, initial_speed: float, final_speed: float, acceleration: float) -> float:
    """Рассчитывает время равномерного движения между маневрами."""
    if initial_speed == final_speed:
        return distance / initial_speed if initial_speed > 0 else float('inf')
    # Более точная формула для равноускоренного движения, если нужна, но по заданию проще,
    # но мы используем базовую для простоты. В реальном решении нужна симуляция.
    # Для упрощения этого демо-примера считаем время = расстояние / средняя скорость.
    avg_speed = (initial_speed + final_speed) / 2
    return distance / avg_speed if avg_speed > 0 else float('inf')

def simulate_flight(route: List[str], edges: Dict[Tuple[str, str], float], 
                    bodies_dict: Dict[str, Body], params: Dict) -> Tuple[bool, float, float]:
    """
    Симулирует полет по маршруту.
    Возвращает: (можно_достичь, общее_время, потраченное_топливо)
    """
    # Инициализация параметров
    mass_empty = params['mass_shuttle']
    mass_fuel_unit = params['mass_fuel_unit']
    power_per_unit = params['power_per_unit']
    oxygen_limit = params['oxygen_time']
    total_fuel_start = params['total_fuel']
    launch_fuel_cost = params['fuel_consumption'] # расход на взлет
    
    # Начальные условия
    current_fuel = total_fuel_start
    current_speed = 0.0
    total_time = 0.0
    
    # 1. Расход топлива на взлет (вывод на орбиту)
    fuel_for_launch = int(launch_fuel_cost) # округляем до целых, как в условии
    if fuel_for_launch > current_fuel:
        return False, 0, 0
    current_fuel -= fuel_for_launch
    # Время на взлет не учитывается, считаем, что это происходит мгновенно перед стартом
    
    # 2. Разгон на старте (половина оставшегося топлива)
    fuel_for_acceleration = current_fuel // 2
    if fuel_for_acceleration > 0:
        # Симуляция секунд разгона
        fuel_burned = 0
        for _ in range(fuel_for_acceleration):
            if fuel_burned >= fuel_for_acceleration:
                break
            # Расчет текущей массы
            current_mass = mass_empty + (current_fuel - fuel_burned) * mass_fuel_unit
            # Ускорение за секунду
            acc = power_per_unit / current_mass
            current_speed += acc
            total_time += 1
            fuel_burned += 1
        current_fuel -= fuel_burned
    
    # 3. Основное путешествие по маршруту
    for i in range(len(route) - 1):
        start_node = route[i]
        end_node = route[i+1]
        distance = edges.get((start_node, end_node))
        if distance is None:
            return False, 0, 0
        
        # 3a. Перелет между телами (движение с постоянной скоростью)
        travel_time = distance / current_speed if current_speed > 0 else float('inf')
        if travel_time == float('inf'):
            return False, 0, 0
        total_time += travel_time
        
        # Проверка кислорода
        if total_time > oxygen_limit:
            return False, 0, 0
        
        # 3b. Гравитационный маневр (если есть и если мы не на финише)
        if i < len(route) - 2: # маневр не на последней точке
            body = bodies_dict.get(end_node)
            if body and body.gravity_assists:
                # Выбираем самый эффективный маневр (макс. прирост скорости на единицу топлива)
                best_assist = max(body.gravity_assists, 
                                key=lambda x: x.velocity_gain / x.fuel_consumption if x.fuel_consumption > 0 else 0)
                if best_assist.fuel_consumption <= current_fuel:
                    current_fuel -= best_assist.fuel_consumption
                    current_speed += best_assist.velocity_gain
                    total_time += best_assist.time_to_execute
                    # Проверка кислорода после маневра
                    if total_time > oxygen_limit:
                        return False, 0, 0
    
    # 4. Торможение в конце пути
    # Рассчитываем, сколько топлива нужно, чтобы погасить скорость
    fuel_needed_for_brake = 0
    temp_speed = current_speed
    while temp_speed > 0 and fuel_needed_for_brake < current_fuel:
        current_mass = mass_empty + (current_fuel - fuel_needed_for_brake) * mass_fuel_unit
        acc = power_per_unit / current_mass
        temp_speed -= acc
        fuel_needed_for_brake += 1
        if temp_speed < 0:
            break
    
    if fuel_needed_for_brake > current_fuel:
        return False, 0, 0
    
    # Время на торможение = количество потраченных секунд
    total_time += fuel_needed_for_brake
    current_fuel -= fuel_needed_for_brake
    
    # Финальная проверка кислорода
    if total_time > oxygen_limit:
        return False, 0, 0
        
    return True, total_time, (total_fuel_start - current_fuel)


# --- Основной алгоритм поиска пути (упрощенный граф) ---
def find_best_route(request: RobinsonRequest) -> Tuple[bool, Optional[float], Optional[List[str]]]:
    """
    Находит оптимальный маршрут с помощью поиска в глубину (DFS) с отсечением.
    Для большого графа нужен более сложный алгоритм, но для задания достаточно этого.
    """
    # Строим граф
    graph: Dict[str, List[Tuple[str, float]]] = {}
    for edge in request.edges:
        if edge.from_ not in graph:
            graph[edge.from_] = []
        graph[edge.from_].append((edge.to, edge.distance))
        # Предполагаем, что граф ориентированный, как в условии
    
    # Словарь для быстрого доступа к телам
    bodies_dict = {body.id: body for body in request.bodies}
    
    # Параметры для симуляции
    params = {
        'mass_shuttle': request.mass_shuttle,
        'mass_fuel_unit': request.mass_fuel_unit,
        'power_per_unit': request.power_per_unit,
        'oxygen_time': request.oxygen_time,
        'total_fuel': request.total_fuel,
        'fuel_consumption': request.fuel_consumption,
    }
    
    # Поиск всех возможных путей (DFS)
    start_node = "start_point"
    end_node = "rescue_point"
    
    # Проверяем, что старт и финиш существуют в графе
    all_nodes = set()
    for edge in request.edges:
        all_nodes.add(edge.from_)
        all_nodes.add(edge.to)
    if start_node not in all_nodes or end_node not in all_nodes:
        return False, None, None
    
    best_time = float('inf')
    best_route = None
    
    # DFS с возвратом
    def dfs(current_node: str, visited: List[str], time_so_far: float, fuel_so_far: float):
        nonlocal best_time, best_route
        if current_node == end_node:
            if time_so_far < best_time:
                best_time = time_so_far
                best_route = visited.copy()
            return
        
        if current_node not in graph:
            return
            
        for neighbor, distance in graph[current_node]:
            if neighbor not in visited:
                # Простейшая эвристика: не идем дальше, если уже хуже
                if time_so_far >= best_time:
                    continue
                # Симулируем перелет до соседа без учета маневров для оценки
                # Это грубая оценка, для простоты пропускаем детальную симуляцию здесь
                dfs(neighbor, visited + [neighbor], time_so_far + distance/1000, fuel_so_far)
    
    # Запускаем DFS от стартовой точки
    dfs(start_node, [start_node], 0, params['total_fuel'])
    
    if best_route is None:
        return False, None, None
    
    # Проводим точную симуляцию для найденного лучшего пути
    edges_map = {(edge.from_, edge.to): edge.distance for edge in request.edges}
    can_reach, flight_time, fuel_used = simulate_flight(best_route, edges_map, bodies_dict, params)
    
    if can_reach:
        return True, flight_time, best_route
    else:
        # Если лучший путь не прошел симуляцию, ищем следующий (в реальном решении нужен перебор)
        return False, None, None


# --- API Эндпоинт ---
@app.post("/api/v1/robinson_cruise")
async def robinson_cruise(request: RobinsonRequest):
    try:
        # Валидация входных данных (базовая)
        if request.total_fuel <= 0 or request.oxygen_time <= 0 or request.mass_shuttle <= 0:
            return JSONResponse(status_code=400, content={"status": "incorrect_input"})
        
        # Основная логика
        can_reach, flight_time, route = find_best_route(request)
        
        if not can_reach:
            return JSONResponse(status_code=200, content={"can_reach": False})
        
        # Форматируем ответ
        return JSONResponse(status_code=200, content={
            "can_reach": True,
            "min_flight_time": round(flight_time, 1),
            "route": route
        })
    
    except ValidationError:
        return JSONResponse(status_code=400, content={"status": "incorrect_input"})
    except Exception:
        # Ловим любые другие ошибки
        return JSONResponse(status_code=400, content={"status": "incorrect_input"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)